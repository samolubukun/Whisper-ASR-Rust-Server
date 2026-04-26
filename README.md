# Whisper ASR Rust Server

A high-performance WebSocket-based speech-to-text server powered by `whisper-rs` (bindings for whisper.cpp) and Silero VAD.

## Prerequisites

- **Rust**: Install via [rustup.rs](https://rustup.rs/)
- **C++ Build Tools**: Required for compiling `whisper-rs`.
  - Windows: Visual Studio with "Desktop development with C++"
  - Linux: `build-essential`
  - macOS: Xcode Command Line Tools

## Model Setup

The server requires two models to be placed in the `models/` directory.

### 1. Whisper Model (`ggml-base.bin`)
The default configuration uses the `base` model for a good balance of speed and accuracy.
- **Download**: [ggml-base.bin (141 MB)](https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin)
- **Path**: `server/models/ggml-base.bin`

> [!TIP]
> You can use other models like `small` or `medium` by downloading them from the same Hugging Face repository and updating the `model_path` in `src/whisper.rs`.

### 2. Silero VAD Model (`silero_vad.onnx`)
Used for voice activity detection to filter noise and segment speech.
- **Download**: [silero_vad.onnx (2 MB)](https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx)
- **Path**: `server/models/silero_vad.onnx`

## Running the Server

1. Ensure the models are in the `models/` folder.
2. Run in release mode for best performance:
   ```bash
   cargo run --release
   ```
3. The server will start on `ws://localhost:4002/ws`.

## Configuration

Settings can be adjusted in `src/whisper.rs` within the `WhisperLocalConfig` struct:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_gpu` | `false` | Set to `true` to enable GPU acceleration (requires CUDA/CoreML/Vulkan setup). |
| `language` | `"en"` | Target language for transcription. |
| `n_threads` | `4` | Number of CPU threads to use. |
| `silence_duration_ms` | `300` | How long to wait for silence before finalizing a segment. |

## WebSocket API

- **Endpoint**: `/ws`
- **Input**: Raw 16-bit Little-Endian PCM audio data (binary).
- **Output**: JSON messages (type `partial` or `final`).

---

## Project Structure

- `src/main.rs`: Entry point, sets up the Axum server and WebSocket routing.
- `src/whisper.rs`: Core logic for Whisper inference, audio buffering, and segment finalization.
- `src/vad.rs`: Implementation of the Silero Voice Activity Detector using the ONNX Runtime.
- `models/`: Directory where the `.bin` and `.onnx` model files must be placed.
- `lib/`: (Optional) Directory for dynamic libraries like `onnxruntime.dll` if needed.

## Implementation Details

### Audio Pipeline
1. **Reception**: Binary chunks are received via WebSocket.
2. **Resampling**: If the client's sample rate isn't 16kHz, the server uses `rubato` to resample the audio.
3. **VAD**: The `SileroVAD` checks for human speech. If silence is detected for `silence_duration_ms`, the current segment is finalized.
4. **Transcription**: Audio is passed to the Whisper `base` model.
5. **Partial Updates**: Every 800ms of speech, a `partial` transcript is sent to the client.
6. **Forced Finalization**: To keep latency low, any speech segment exceeding 7 seconds is automatically finalized and split.

### Model Path Configuration
If you wish to change the default model filenames or locations, you can modify them in `src/whisper.rs` within the `WhisperLocalConfig` implementation:

```rust
// src/whisper.rs
impl Default for WhisperLocalConfig {
    fn default() -> Self {
        Self {
            model_path: "models/ggml-base.bin".to_string(),
            vad_model_path: "models/silero_vad.onnx".to_string(),
            // ...
        }
    }
}
```

### Core Dependencies
- **axum**: High-performance web framework for the WebSocket server.
- **whisper-rs**: Rust bindings for the C++ `whisper.cpp` engine.
- **ort**: ONNX Runtime bindings for running the Silero VAD.
- **rubato**: Professional-grade audio resampling.
