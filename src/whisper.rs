use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::vad::SileroVAD;
use rubato::{Resampler, SincFixedIn, SincInterpolationType, WindowFunction};

// ── Types ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    pub punctuated_word: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TranscriptEvent {
    Connected,
    Disconnected,
    SpeechStarted,
    Partial {
        transcript: String,
        words: Vec<Word>,
    },
    Final {
        transcript: String,
        words: Vec<Word>,
        confidence: f64,
        speech_final: bool,
    },
}

// ── Config ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct WhisperLocalConfig {
    pub model_path: String,
    pub vad_model_path: String,
    pub sample_rate: u32,
    pub language: String,
    pub silence_duration_ms: u32,
    pub min_speech_duration_ms: u32,
    pub n_threads: i32,
    pub use_gpu: bool,
    pub audio_context: i32,
    pub no_speech_threshold: f32,
}

impl Default for WhisperLocalConfig {
    fn default() -> Self {
        Self {
            model_path: "models/ggml-base.bin".to_string(),
            vad_model_path: "models/silero_vad.onnx".to_string(),
            sample_rate: 16000,
            language: "en".to_string(),
            silence_duration_ms: 300,
            min_speech_duration_ms: 100,
            n_threads: 4,
            use_gpu: false,
            audio_context: 768,
            no_speech_threshold: 0.4,
        }
    }
}

// ── Client ───────────────────────────────────────────────────────────────────

pub struct WhisperLocalClient {
    context: Arc<WhisperContext>,
    config: WhisperLocalConfig,
}

impl WhisperLocalClient {
    pub fn new(config: WhisperLocalConfig) -> Result<Self> {
        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(config.use_gpu);
        
        let context = WhisperContext::new_with_params(&config.model_path, ctx_params)
            .map_err(|e| anyhow!("Failed to load Whisper model: {}", e))?;

        Ok(Self {
            context: Arc::new(context),
            config,
        })
    }

    pub async fn connect(
        &self,
        mut audio_rx: mpsc::Receiver<Vec<u8>>,
        event_tx: mpsc::Sender<TranscriptEvent>,
    ) -> Result<()> {
        let mut session = WhisperSession::new(self.config.sample_rate);
        let mut vad = SileroVAD::new(&self.config.vad_model_path, 16000) // VAD always uses 16kHz
            .map_err(|e| anyhow!("Failed to initialize VAD: {}", e))?;

        let _ = event_tx.send(TranscriptEvent::Connected).await;

        let mut vad_buffer = Vec::new();

        while let Some(data) = audio_rx.recv().await {
            if data.is_empty() {
                break;
            }

            let pcm_samples = bytes_to_f32_pcm(&data);
            if pcm_samples.is_empty() {
                continue;
            }

            // Resample to 16kHz if necessary
            let samples = if self.config.sample_rate != 16000 {
                resample_to_16khz(&pcm_samples, self.config.sample_rate, 1)?
            } else {
                pcm_samples
            };

            session.speech_buffer.add_samples(&samples);
            vad_buffer.extend(samples);

            // Only run VAD when we have accumulated enough samples (~100ms)
            if vad_buffer.len() >= 1536 {
                let energy = (vad_buffer.iter().map(|s| s * s).sum::<f32>() / vad_buffer.len() as f32).sqrt();
                
                let speech_detected = if energy < 0.01 {
                    false
                } else {
                    vad.is_speech(&vad_buffer).map_err(|e| anyhow!("VAD error: {}", e))?
                };

                if speech_detected {
                    if !session.is_speaking {
                        tracing::info!("[Whisper] Speech started");
                        session.is_speaking = true;
                        session.speech_start_time = Some(Instant::now());
                        session.last_speech_end = None;
                        session.last_partial_time = Some(Instant::now());
                        let _ = event_tx.send(TranscriptEvent::SpeechStarted).await;
                    }

                    // Forced Finalization: If speech is too long (7 seconds), force a final transcription
                    if let Some(start_time) = session.speech_start_time {
                        if start_time.elapsed().as_millis() >= 7000 {
                            tracing::info!("[Whisper] Speech duration limit reached, forcing finalization...");
                            let speech_samples = session.speech_buffer.get_samples();
                            let ctx = self.context.clone();
                            let cfg = self.config.clone();

                            let result = tokio::task::spawn_blocking(move || {
                                Self::transcribe_with_ctx(&ctx, &cfg, &speech_samples, false)
                            }).await.map_err(|e| anyhow!("Forced final task error: {}", e))??;

                            let (transcription, words, confidence) = result;
                            if !transcription.is_empty() {
                                let _ = event_tx.send(TranscriptEvent::Final {
                                    transcript: transcription,
                                    words,
                                    confidence,
                                    speech_final: false, // Indicate this is a forced split, not end of speech
                                }).await;
                            }

                            // Reset timers but stay in "is_speaking" state
                            session.speech_start_time = Some(Instant::now());
                            session.last_partial_time = Some(Instant::now());
                            session.speech_buffer.clear_with_preroll();
                        }
                    }

                    // Real-time partial transcription every 800ms
                    if let Some(last_partial) = session.last_partial_time {
                        if last_partial.elapsed().as_millis() >= 800 {
                            let speech_samples = session.speech_buffer.get_samples();
                            if speech_samples.len() >= 16000 {
                                let ctx = self.context.clone();
                                let cfg = self.config.clone();

                                let result = tokio::task::spawn_blocking(move || {
                                    // Use partial=false even for partials if we want word-level timestamps?
                                    // Actually, let's keep partial=true for speed but update transcribe_with_ctx
                                    Self::transcribe_with_ctx(&ctx, &cfg, &speech_samples, true)
                                }).await.map_err(|e| anyhow!("Partial task error: {}", e))??;

                                let (transcription, words, _) = result;
                                if !transcription.is_empty() {
                                    let _ = event_tx.send(TranscriptEvent::Partial {
                                        transcript: transcription,
                                        words,
                                    }).await;
                                }
                            }
                            session.last_partial_time = Some(Instant::now());
                        }
                    }

                    session.last_speech_end = None;
                } else if session.is_speaking {
                    if session.last_speech_end.is_none() {
                        session.last_speech_end = Some(Instant::now());
                    }

                    if let Some(last_end) = session.last_speech_end {
                        if last_end.elapsed().as_millis() as u32 >= self.config.silence_duration_ms {
                            tracing::info!("[Whisper] Speech ended naturally, finalizing...");
                            let duration_ms = (session.speech_buffer.duration_seconds() * 1000.0) as u32;

                            if duration_ms >= self.config.min_speech_duration_ms {
                                let speech_samples = session.speech_buffer.get_samples();
                                let ctx = self.context.clone();
                                let cfg = self.config.clone();

                                let result = tokio::task::spawn_blocking(move || {
                                    Self::transcribe_with_ctx(&ctx, &cfg, &speech_samples, false)
                                }).await.map_err(|e| anyhow!("Final task error: {}", e))??;

                                let (transcription, words, confidence) = result;

                                if !transcription.is_empty() {
                                    let _ = event_tx.send(TranscriptEvent::Final {
                                        transcript: transcription,
                                        words,
                                        confidence,
                                        speech_final: true,
                                    }).await;
                                }
                            }

                            session.is_speaking = false;
                            session.speech_start_time = None;
                            session.last_speech_end = None;
                            session.last_partial_time = None;
                            session.speech_buffer.clear_with_preroll();
                        }
                    }
                }
                vad_buffer.clear();
            }
        }

        let _ = event_tx.send(TranscriptEvent::Disconnected).await;
        Ok(())
    }

    fn transcribe_with_ctx(
        context: &WhisperContext,
        config: &WhisperLocalConfig,
        samples: &[f32],
        is_partial: bool,
    ) -> Result<(String, Vec<Word>, f64)> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(config.n_threads);
        params.set_language(Some(&config.language));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(true);
        params.set_token_timestamps(true);
        params.set_initial_prompt("The following is a spoken transcript. Numbers are written out as words.");
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_temperature(0.0);
        params.set_no_speech_thold(config.no_speech_threshold);
        params.set_audio_ctx(config.audio_context);

        if is_partial {
            params.set_single_segment(true);
        } else {
            params.set_split_on_word(true);
        }

        let mut state = context.create_state().map_err(|e| anyhow!("Failed to create state: {}", e))?;
        state.full(params, samples).map_err(|e| anyhow!("Inference failed: {}", e))?;

        let mut full_text = String::new();
        let mut words = Vec::new();
        let mut total_logprob = 0.0f32;
        let mut token_count = 0;

        let segment_count = state.full_n_segments().map_err(|e| anyhow!("Segment error: {}", e))?;
        for i in 0..segment_count {
            let text = state.full_get_segment_text(i).map_err(|e| anyhow!("Text error: {}", e))?;
            let start = state.full_get_segment_t0(i).unwrap_or(0) as f64 / 100.0;
            let end = state.full_get_segment_t1(i).unwrap_or(0) as f64 / 100.0;

            let trimmed = text.trim();
            if !trimmed.is_empty() {
                full_text.push_str(trimmed);
                full_text.push(' ');

                let n_tokens = state.full_n_tokens(i).unwrap_or(0);
                let mut segment_logprob = 0.0f32;
                let mut segment_token_count = 0;

                for j in 0..n_tokens {
                    let token_data = state.full_get_token_data(i, j).unwrap();
                    if token_data.id < context.token_eot() {
                        segment_logprob += token_data.plog;
                        segment_token_count += 1;
                    }
                }

                let segment_confidence = if segment_token_count > 0 {
                    (segment_logprob / segment_token_count as f32).exp() as f64
                } else {
                    0.0
                };

                total_logprob += segment_logprob;
                token_count += segment_token_count;

                words.push(Word {
                    text: trimmed.to_lowercase(),
                    start,
                    end,
                    confidence: segment_confidence,
                    punctuated_word: Some(trimmed.to_string()),
                });
            }
        }

        let avg_confidence = if token_count > 0 {
            (total_logprob / token_count as f32).exp() as f64
        } else {
            0.0
        };

        let cleaned_text = full_text.trim()
            .trim_end_matches('.')
            .trim_end_matches(',')
            .trim_end_matches('?')
            .trim_end_matches('!')
            .trim()
            .to_string();

        Ok((cleaned_text, words, avg_confidence))
    }
}

// ── Session State ─────────────────────────────────────────────────────────────

struct WhisperSession {
    speech_buffer: AudioBuffer,
    is_speaking: bool,
    last_speech_end: Option<Instant>,
    last_partial_time: Option<Instant>,
    speech_start_time: Option<Instant>,
}

impl WhisperSession {
    fn new(sample_rate: u32) -> Self {
        Self {
            speech_buffer: AudioBuffer::new(sample_rate, 15.0),
            is_speaking: false,
            last_speech_end: None,
            last_partial_time: None,
            speech_start_time: None,
        }
    }
}

// ── Audio Buffer ──────────────────────────────────────────────────────────────

struct AudioBuffer {
    samples: VecDeque<f32>,
    sample_rate: u32,
    max_duration_seconds: f32,
}

impl AudioBuffer {
    fn new(sample_rate: u32, max_duration_seconds: f32) -> Self {
        Self {
            samples: VecDeque::new(),
            sample_rate,
            max_duration_seconds,
        }
    }

    fn add_samples(&mut self, samples: &[f32]) {
        self.samples.extend(samples);
        let max_samples = (self.sample_rate as f32 * self.max_duration_seconds) as usize;
        while self.samples.len() > max_samples {
            self.samples.pop_front();
        }
    }

    fn get_samples(&self) -> Vec<f32> {
        self.samples.iter().copied().collect()
    }

    fn clear_with_preroll(&mut self) {
        let keep_samples = (self.sample_rate as f32 * 0.5) as usize;
        if self.samples.len() > keep_samples {
            let drain_to = self.samples.len() - keep_samples;
            self.samples.drain(0..drain_to);
        }
    }

    fn duration_seconds(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

pub fn bytes_to_f32_pcm(data: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() / 2);
    for chunk in data.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(sample as f32 / 32768.0);
    }
    out
}

pub fn resample_to_16khz(
    audio_data: &[f32],
    sample_rate: u32,
    channels: usize,
) -> Result<Vec<f32>> {
    if sample_rate == 16000 {
        return Ok(audio_data.to_vec());
    }

    // Setup resampler
    let params = rubato::SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    // Prepare input as channel separated data
    let frames = audio_data.len() / channels;
    let mut input_frames = vec![Vec::with_capacity(frames); channels];

    for frame in 0..frames {
        for ch in 0..channels {
            input_frames[ch].push(audio_data[frame * channels + ch]);
        }
    }

    // Create resampler
    let mut resampler = SincFixedIn::<f32>::new(
        16000 as f64 / sample_rate as f64,
        2.0,
        params,
        frames, 
        channels,
    ).map_err(|e| anyhow!("Failed to create resampler: {}", e))?;

    // Process all frames at once
    let resampled_channels = resampler.process(&input_frames, None)
        .map_err(|e| anyhow!("Resampling failed: {}", e))?;

    // Get delay information
    let delay = resampler.output_delay();

    // Calculate expected output length
    let expected_len = (frames as f64 * 16000 as f64 / sample_rate as f64) as usize;

    // Interleave the output back
    let mut output = Vec::with_capacity(expected_len * channels);
    for frame_idx in delay..resampled_channels[0].len().min(delay + expected_len) {
        for ch in 0..channels {
            output.push(resampled_channels[ch][frame_idx]);
        }
    }

    Ok(output)
}
