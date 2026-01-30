import express from "express";
import https from "https";
import fs from "fs";
import path from "path";
import crypto from "crypto";
import { fileURLToPath } from "url";
import { Server } from "socket.io";
import mediasoup from "mediasoup";
import { spawn } from "child_process";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/* ======================
   BASIC SERVER
====================== */
const app = express();

// Serve static files (HTML)
app.use(express.static(path.join(__dirname)));

const server = https.createServer({
  key: fs.readFileSync(path.join(__dirname, "certs/server.key")),
  cert: fs.readFileSync(path.join(__dirname, "certs/server.crt"))
}, app);

const io = new Server(server, {
  cors: { origin: "*" },
  transports: ["websocket"]
});

/* ======================
   MEDIASOUP GLOBALS
====================== */
let worker;
let router;

const cameras = new Map();

/* ======================
   START MEDIASOUP
====================== */
async function startMediasoup() {
  worker = await mediasoup.createWorker({
    rtcMinPort: 40000,
    rtcMaxPort: 40100
  });

  router = await worker.createRouter({
    mediaCodecs: [
      {
        kind: "video",
        mimeType: "video/VP8",
        clockRate: 90000
      }
    ]
  });

  console.log("🧠 mediasoup started");
}

await startMediasoup();

/* ======================
   SOCKET LOGIC
====================== */
io.on("connection", (socket) => {
  console.log("🟢 Client connected:", socket.id);

  socket.on("camera-ready", async ({ name }) => {
    // Server generates unique cameraId
    const cameraId = `cam-${crypto.randomBytes(4).toString("hex")}`;
    
    console.log(`📷 camera-ready: ${cameraId} (name: ${name || "unnamed"})`);

    /* --- Create WebRTC Transport --- */
    const transport = await router.createWebRtcTransport({
      listenIps: [{ ip: "0.0.0.0", announcedIp: "192.168.0.100" }],
      enableUdp: true,
      enableTcp: true,
      preferUdp: true
    });

    cameras.set(cameraId, {
      socketId: socket.id,
      transport,
      producer: null,
      recorder: null,
      name: name || "unnamed"
    });

    // Send cameraId back to client - client must use this for all subsequent calls
    socket.emit("transport-created", {
      cameraId,  // Server-assigned ID
      id: transport.id,
      iceParameters: transport.iceParameters,
      iceCandidates: transport.iceCandidates,
      dtlsParameters: transport.dtlsParameters,
      rtpCapabilities: router.rtpCapabilities
    });

    console.log(`📊 Active cameras: ${cameras.size}`);
  });

  socket.on("connect-transport", async ({ cameraId, dtlsParameters }, callback) => {
    console.log("🔁 connect-transport received:", cameraId);
  
    const cam = cameras.get(cameraId);
    if (!cam) {
      console.error("❌ Camera not found:", cameraId);
      return;
    }
  
    await cam.transport.connect({ dtlsParameters });
  
    console.log("✅ Transport DTLS connected:", cameraId);
  
    callback(); // 🔴 THIS IS REQUIRED
  });
  

  socket.on("produce", async ({ cameraId, kind, rtpParameters }, callback) => {
    const cam = cameras.get(cameraId);
  
    cam.producer = await cam.transport.produce({
      kind,
      rtpParameters
    });
  
    console.log("🎥 Producer created:", cameraId, cam.producer.id);
  
    callback({ id: cam.producer.id }); // ✅ REAL ID
  
    await startRecording(cameraId);
  });

  socket.on("stop-camera", async ({ cameraId }, callback) => {
    console.log("🛑 stop-camera received:", cameraId);
    
    const cam = cameras.get(cameraId);
    if (!cam) {
      console.error("❌ Camera not found:", cameraId);
      callback?.({ success: false, error: "Camera not found" });
      return;
    }

    const savedFile = cam.recorder?.outputPath || "unknown";
    await cleanupCamera(cameraId, socket, true);
    console.log("✅ Camera stopped and recording saved:", cameraId);
    console.log(`📁 Saved to: ${savedFile}`);
    
    callback?.({ success: true, file: savedFile });
  });

  socket.on("disconnect", async () => {
    console.log("🔴 Client disconnected:", socket.id);
    // Clean up ALL cameras for this socket
    for (const [cameraId, cam] of cameras.entries()) {
      if (cam.socketId === socket.id) {
        await cleanupCamera(cameraId, null, true);
      }
    }
    console.log(`📊 Active cameras: ${cameras.size}`);
  });
});
/* ======================
   RECORDING LOGIC
====================== */
let nextRtpPort = 5004; // Starting port for FFmpeg RTP receivers

async function startRecording(cameraId) {
  const cam = cameras.get(cameraId);

  // Assign unique port for FFmpeg to listen on
  const ffmpegPort = nextRtpPort;
  nextRtpPort += 2;

  // Create PlainTransport - we'll tell it to SEND to FFmpeg's port
  const plainTransport = await router.createPlainTransport({
    listenIp: { ip: "127.0.0.1" },
    rtcpMux: true,
    comedia: false // We will manually connect
  });

  // Create consumer to get RTP from the producer
  const consumer = await plainTransport.consume({
    producerId: cam.producer.id,
    rtpCapabilities: router.rtpCapabilities,
    paused: true // Start paused until FFmpeg is ready
  });

  const payloadType = consumer.rtpParameters.codecs[0].payloadType;

  // SDP tells FFmpeg to listen on ffmpegPort
  const sdp = `v=0
o=- 0 0 IN IP4 127.0.0.1
s=mediasoup
c=IN IP4 127.0.0.1
t=0 0
m=video ${ffmpegPort} RTP/AVP ${payloadType}
a=rtpmap:${payloadType} VP8/90000
a=recvonly`;

  // Create directory per camera
  const cameraDir = path.join(__dirname, `recordings/${cameraId}`);
  if (!fs.existsSync(cameraDir)) {
    fs.mkdirSync(cameraDir, { recursive: true });
  }

  const sdpPath = path.join(cameraDir, `stream.sdp`);
  fs.writeFileSync(sdpPath, sdp);

  // Create temp directory for frame buffers
  const tempDir = path.join(__dirname, "temp_frames");
  if (!fs.existsSync(tempDir)) {
    fs.mkdirSync(tempDir, { recursive: true });
  }

  console.log(`🎬 Starting real-time analysis: ${cameraId}`);
  console.log(`   FFmpeg will listen on port: ${ffmpegPort}`);
  console.log(`   Payload type: ${payloadType}`);

  // Start FFmpeg first - it needs to bind to the port
  const ffmpeg = spawn("ffmpeg", [
    "-y",
    "-loglevel", "error",
    "-protocol_whitelist", "file,udp,rtp",
    "-fflags", "+genpts+discardcorrupt",
    "-flags", "low_delay",
    "-strict", "experimental",
    "-reorder_queue_size", "0",
    "-i", sdpPath,
    "-vf", "fps=1",
    "-f", "image2pipe",
    "-vcodec", "mjpeg",
    "-q:v", "3",
    "-"
  ]);

  ffmpeg.stderr.on("data", (data) => {
    const msg = data.toString().trim();
    if (msg && (msg.includes("error") || msg.includes("Error"))) {
      console.error(`FFmpeg error (${cameraId}):`, msg);
    }
  });

  ffmpeg.on("error", (err) => {
    console.error(`❌ FFmpeg error (${cameraId}):`, err.message);
  });

  // Wait for FFmpeg to start and bind to port
  await new Promise(resolve => setTimeout(resolve, 2000));

  // Connect transport
  await plainTransport.connect({
    ip: "127.0.0.1",
    port: ffmpegPort
  });
  console.log(`✅ PlainTransport connected → sending RTP to port ${ffmpegPort}`);

  // Request keyframe and resume consumer
  await consumer.requestKeyFrame();
  console.log(`🔑 Keyframe requested from producer`);
  
  await consumer.resume();
  console.log(`▶️ Consumer resumed - streaming started: ${cameraId}`);
  
  // Wait a bit for stream to stabilize
  await new Promise(resolve => setTimeout(resolve, 1000));

  // Start real-time analysis for this specific camera
  const socket = io.sockets.sockets.get(cam.socketId);
  if (socket) {
    startRealtimeAnalysis(cameraId, ffmpeg, socket);
  }

  cam.recorder = { 
    plainTransport, 
    consumer, 
    ffmpeg, 
    rtpPort: ffmpegPort,
    analysisActive: true
  };
}

/**
 * Start real-time analysis for a camera
 */
async function startRealtimeAnalysis(cameraId, ffmpegProcess, socket) {
  try {
    const { analyzeStreamRealtime } = await import("./ml.js");
    
    console.log(`🤖 Starting real-time analysis for ${cameraId}`);
    
    analyzeStreamRealtime(ffmpegProcess, socket, cameraId, {})
      .catch(err => {
        if (err.message !== "Stream ended") {
          console.error(`Analysis error (${cameraId}):`, err.message);
        }
      });
    
  } catch (err) {
    console.error(`Error starting analysis (${cameraId}):`, err.message);
  }
}

/* ======================
   CLEANUP
====================== */
async function cleanupCamera(cameraId, socket = null, triggerAnalysis = false) {
  const cam = cameras.get(cameraId);
  if (!cam) return;

  console.log("❌ Cleaning up:", cameraId);

  const ffmpegProcess = cam.recorder?.ffmpeg;
  const socketId = cam.socketId;

  // Close mediasoup resources
  cam.producer?.close();
  cam.transport?.close();
  cam.recorder?.consumer?.close();
  cam.recorder?.plainTransport?.close();

  // Gracefully stop FFmpeg
  if (ffmpegProcess) {
    ffmpegProcess.kill("SIGTERM");
    
    // Wait for FFmpeg to finish
    await new Promise((resolve) => {
      ffmpegProcess.on("close", (code) => {
        console.log(`📼 FFmpeg closed (${cameraId}), exit code: ${code}`);
        resolve();
      });
      
      // Timeout after 5 seconds
      setTimeout(() => {
        if (!ffmpegProcess.killed) {
          console.log(`⚠️ FFmpeg timeout, force killing (${cameraId})`);
          ffmpegProcess.kill("SIGKILL");
        }
        resolve();
      }, 5000);
    });
  }

  // Remove from cameras map
  cameras.delete(cameraId);
  
  // Notify client that analysis stopped
  const targetSocket = io.sockets.sockets.get(socketId);
  if (targetSocket && targetSocket.connected) {
    targetSocket.emit("analysis-stopped", { cameraId });
  }
}

/* ======================
   START SERVER
====================== */
server.listen(3000, "0.0.0.0", () => {
  console.log("🚀 Server running on https://192.168.0.100:3000");
});
