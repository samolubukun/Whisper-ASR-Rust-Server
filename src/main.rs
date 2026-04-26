mod vad;
mod whisper;

use std::sync::Arc;
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    response::IntoResponse,
    routing::get,
    Router,
};
use tokio::sync::mpsc;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use tower_http::cors::CorsLayer;
use futures_util::{StreamExt, SinkExt};

use crate::whisper::{WhisperLocalClient, WhisperLocalConfig, TranscriptEvent};

#[tokio::main]
async fn main() {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new("info"))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let config = WhisperLocalConfig::default();
    let client = Arc::new(
        WhisperLocalClient::new(config).expect("Failed to initialize Whisper ASR engine")
    );

    tracing::info!("Whisper ASR Server listening on ws://0.0.0.0:4002/ws");

    let app = Router::new()
        .route("/ws", get(ws_handler))
        .layer(CorsLayer::permissive())
        .with_state(client);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:4002").await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    axum::extract::State(client): axum::extract::State<Arc<WhisperLocalClient>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, client))
}

async fn handle_socket(socket: WebSocket, client: Arc<WhisperLocalClient>) {
    let (mut sender, mut receiver) = socket.split();
    let (audio_tx, audio_rx) = mpsc::channel::<Vec<u8>>(128);
    let (event_tx, mut event_rx) = mpsc::channel::<TranscriptEvent>(64);

    let asr_task = tokio::spawn(async move {
        if let Err(e) = client.connect(audio_rx, event_tx).await {
            tracing::error!("ASR session error: {}", e);
        }
    });

    let send_task = tokio::spawn(async move {
        while let Some(event) = event_rx.recv().await {
            let json = serde_json::to_string(&event).unwrap_or_default();
            if sender.send(Message::Text(json.into())).await.is_err() {
                break;
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        match msg {
            Message::Binary(data) => {
                tracing::debug!("Received binary audio: {} bytes", data.len());
                if audio_tx.send(data.to_vec()).await.is_err() {
                    break;
                }
            }
            Message::Close(_) => {
                let _ = audio_tx.send(vec![]).await; // Signal EOF
                break;
            }
            _ => {}
        }
    }

    asr_task.abort();
    send_task.abort();
    tracing::info!("Client disconnected");
}
