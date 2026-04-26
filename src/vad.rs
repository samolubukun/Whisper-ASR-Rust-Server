use std::path::Path;
use std::sync::{Arc, Mutex};
use ndarray::{Array2, ArrayD, IxDyn};
use anyhow::{anyhow, Result};
use once_cell::sync::Lazy;
use dashmap::DashMap;

static LOADED_VAD_MODELS: Lazy<DashMap<String, Arc<Mutex<ort::session::Session>>>> = Lazy::new(|| {
    DashMap::new()
});

pub struct SileroVAD {
    session: Arc<Mutex<ort::session::Session>>,
    sample_rate: ArrayD<i64>,
    state: ArrayD<f32>,
}

impl SileroVAD {
    pub fn new(model_path: impl AsRef<Path>, sample_rate: u32) -> Result<Self> {
        let model_path_str = model_path.as_ref().to_string_lossy().to_string();

        let session = if let Some(existing) = LOADED_VAD_MODELS.get(&model_path_str) {
            existing.clone()
        } else {
            let new_session = ort::session::Session::builder()?
                .commit_from_file(model_path.as_ref())?;
            let session_arc = Arc::new(Mutex::new(new_session));
            LOADED_VAD_MODELS.insert(model_path_str, session_arc.clone());
            session_arc
        };

        let state = ArrayD::zeros(IxDyn(&[2, 1, 128]));
        let sample_rate_tensor = ArrayD::from_shape_vec(IxDyn(&[1]), vec![sample_rate as i64]).unwrap();

        Ok(Self {
            session,
            sample_rate: sample_rate_tensor,
            state,
        })
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    pub fn is_speech(&mut self, audio_frame: &[f32]) -> Result<bool> {
        const WINDOW_SIZE: usize = 480;

        let mut speech_detected = false;

        for chunk in audio_frame.chunks(WINDOW_SIZE) {
            let mut data = chunk.to_vec();
            if data.len() < WINDOW_SIZE {
                data.resize(WINDOW_SIZE, 0.0);
            }

            let frame = Array2::from_shape_vec((1, WINDOW_SIZE), data).unwrap();

            let inps = ort::inputs![
                frame,
                std::mem::take(&mut self.state),
                self.sample_rate.clone(),
            ]?;

            let session_guard = self.session.lock().map_err(|e| anyhow!("Failed to lock VAD session: {}", e))?;
            let res = session_guard.run(inps)?;

            let new_state_view = res.get("stateN").unwrap().try_extract_tensor::<f32>()?;
            self.state = new_state_view.to_owned().into_dyn();

            let prob_view = res.get("output").unwrap().try_extract_tensor::<f32>()?;
            let prob = prob_view[[0, 0]];

            if prob > 0.5 {
                speech_detected = true;
            }
        }

        Ok(speech_detected)
    }
}
