import * as ort from "onnxruntime-node";
import sharp from "sharp";
import { spawn } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Path to your ONNX model
const MODEL_PATH = path.join(__dirname, "../aimodels/best_0006ft.onnx");

// Model input size (YOLO default is 640)
const INPUT_SIZE = 640;

// Confidence threshold for detections
const CONFIDENCE_THRESHOLD = 0.5;

// Class names (only 1 class: mechanical_tool)
const CLASS_NAMES = ['mechanical_tool'];

// Cache the ONNX session
let session = null;

/**
 * Load ONNX model
 */
async function loadModel() {
  if (!session) {
    console.log("🧠 Loading ONNX model...");
    console.log(`   Model path: ${MODEL_PATH}`);
    
    if (!fs.existsSync(MODEL_PATH)) {
      throw new Error(`Model file not found: ${MODEL_PATH}`);
    }
    
    session = await ort.InferenceSession.create(MODEL_PATH);
    console.log("✅ ONNX model loaded!");
    console.log(`   Input names: ${session.inputNames}`);
    console.log(`   Output names: ${session.outputNames}`);
  }
  return session;
}

/**
 * Extract frames from video using FFmpeg
 */
function extractFrames(videoPath, outputDir, fps = 1) {
  return new Promise((resolve, reject) => {
    if (!fs.existsSync(outputDir)) {
      fs.mkdirSync(outputDir, { recursive: true });
    }

    const outputPattern = path.join(outputDir, "frame_%04d.jpg");

    console.log(`📸 Extracting frames at ${fps} fps...`);

    const ffmpeg = spawn("ffmpeg", [
      "-y",
      "-i", videoPath,
      "-vf", `fps=${fps}`,
      "-q:v", "2",
      outputPattern
    ]);

    ffmpeg.on("close", (code) => {
      if (code === 0) {
        const frames = fs.readdirSync(outputDir)
          .filter(f => f.startsWith("frame_") && f.endsWith(".jpg"))
          .sort()
          .map(f => path.join(outputDir, f));
        
        console.log(`✅ Extracted ${frames.length} frames`);
        resolve(frames);
      } else {
        reject(new Error(`FFmpeg exited with code ${code}`));
      }
    });

    ffmpeg.on("error", reject);
  });
}


/**
 * Draw bounding boxes on image and save (like Python draw_predictions)
 * Uses green boxes and displays total count on top right
 */
async function drawBoundingBoxes(imagePath, detections, outputPath) {
  try {
    // Get original image dimensions
    const metadata = await sharp(imagePath).metadata();
    const width = metadata.width;
    const height = metadata.height;
    
    // Filter detections that have bbox
    const detectionsWithBbox = detections.filter(d => d.bbox && d.bbox.length >= 4);
    
    if (detectionsWithBbox.length === 0) {
      // No boxes to draw, just copy original
      fs.copyFileSync(imagePath, outputPath);
      return false;
    }
    
    const totalCount = detectionsWithBbox.length;
    
    // Create SVG overlays for bounding boxes (green like Python)
    const svgOverlays = detectionsWithBbox.map((det) => {
      // Bbox is already in original image coordinates (transformed)
      let x1 = Math.round(det.bbox[0]);
      let y1 = Math.round(det.bbox[1]);
      let x2 = Math.round(det.bbox[2]);
      let y2 = Math.round(det.bbox[3]);
      
      // Clip to image bounds
      x1 = Math.max(0, Math.min(x1, width - 1));
      y1 = Math.max(0, Math.min(y1, height - 1));
      x2 = Math.max(0, Math.min(x2, width));
      y2 = Math.max(0, Math.min(y2, height));
      
      if (x2 <= x1 || y2 <= y1) {
        return null; // Skip invalid boxes
      }
      
      const boxWidth = x2 - x1;
      const boxHeight = y2 - y1;
      const label = `${det.class} ${(det.confidence * 100).toFixed(2)}`;
      
      // Create SVG with green box and label (like Python: green boxes)
      const svg = `
        <svg width="${width}" height="${height}">
          <rect x="${x1}" y="${y1}" width="${boxWidth}" height="${boxHeight}" 
                fill="none" stroke="rgb(0,255,0)" stroke-width="2"/>
          <rect x="${x1}" y="${Math.max(0, y1 - 20)}" width="${label.length * 7 + 10}" height="20" 
                fill="rgb(0,255,0)" stroke="none"/>
          <text x="${x1 + 5}" y="${Math.max(15, y1 - 5)}" 
                fill="rgb(0,0,0)" font-size="12" font-weight="bold">
            ${label}
          </text>
        </svg>
      `;
      
      return {
        input: Buffer.from(svg),
        top: 0,
        left: 0
      };
    }).filter(Boolean); // Remove null entries
    
    // Create total count overlay (top right, green background like Python)
    const totalText = `Total: ${totalCount}`;
    const fontScale = Math.max(1.8, Math.min(width, height) / 400);
    const textWidth = totalText.length * (fontScale * 10);
    const textHeight = fontScale * 25;
    const margin = 20;
    const pad = 15;
    
    const totalCountSvg = `
      <svg width="${width}" height="${height}">
        <rect x="${width - textWidth - margin - pad * 2}" y="${margin}" 
              width="${textWidth + pad * 2}" height="${textHeight + pad * 2}" 
              fill="rgb(0,255,0)" stroke="rgb(0,0,0)" stroke-width="4"/>
        <text x="${width - textWidth - margin - pad}" y="${margin + pad + textHeight}" 
              fill="rgb(0,0,0)" font-size="${fontScale * 16}" font-weight="bold">
          ${totalText}
        </text>
      </svg>
    `;
    
    // Composite all overlays
    await sharp(imagePath)
      .composite([
        ...svgOverlays,
        {
          input: Buffer.from(totalCountSvg),
          top: 0,
          left: 0
        }
      ])
      .toFile(outputPath);
    
    return true;
  } catch (error) {
    console.error(`Error drawing boxes: ${error.message}`);
    // If drawing fails, just copy original
    fs.copyFileSync(imagePath, outputPath);
    return false;
  }
}

/**
 * Preprocess image with letterbox padding (like YOLO's pad_image_to_square)
 * Returns preprocessed tensor and padding info for coordinate transformation
 */
async function preprocessImage(imagePath) {
  // Get original image dimensions
  const metadata = await sharp(imagePath).metadata();
  const origW = metadata.width;
  const origH = metadata.height;
  
  // Calculate scale to fit within 640x640
  const scale = Math.min(INPUT_SIZE / origW, INPUT_SIZE / origH);
  const newW = Math.round(origW * scale);
  const newH = Math.round(origH * scale);
  
  // Calculate padding
  const padW = Math.floor((INPUT_SIZE - newW) / 2);
  const padH = Math.floor((INPUT_SIZE - newH) / 2);
  
  // Create blank 640x640 canvas with padding color (gray like YOLO)
  const blankCanvas = sharp({
    create: {
      width: INPUT_SIZE,
      height: INPUT_SIZE,
      channels: 3,
      background: { r: 114, g: 114, b: 114 }
    }
  });
  
  // Read and convert image to RGB (no alpha)
  const inputImage = await sharp(imagePath)
    .removeAlpha()
    .toColorspace('srgb')
    .toBuffer();
  
  // Resize original image
  const resizedImage = await sharp(inputImage)
    .resize(newW, newH, { fit: "fill" })
    .removeAlpha()
    .toBuffer();
  
  // Composite resized image onto blank canvas (centered)
  const processedImage = await blankCanvas
    .composite([{
      input: resizedImage,
      left: padW,
      top: padH
    }])
    .removeAlpha()
    .toColorspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true });
  
  const data = processedImage.data;
  const info = processedImage.info;
  
  // Verify buffer size matches expected (640x640x3 = 1,228,800 bytes)
  const expectedSize = INPUT_SIZE * INPUT_SIZE * 3;
  if (data.length !== expectedSize) {
    throw new Error(`Buffer size mismatch: expected ${expectedSize}, got ${data.length}. Image size: ${info.width}x${info.height}, channels: ${info.channels || 'unknown'}`);
  }
  
  if (info.channels !== 3) {
    throw new Error(`Expected 3 channels (RGB), got ${info.channels} channels`);
  }
  
  // Convert to float32 array - YOLO expects CHW format (channels, height, width)
  const float32Data = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  
  // Convert RGB to CHW format, normalize to 0-1
  for (let c = 0; c < 3; c++) {
    for (let h = 0; h < INPUT_SIZE; h++) {
      for (let w = 0; w < INPUT_SIZE; w++) {
        const srcIdx = (h * INPUT_SIZE + w) * 3 + c;
        const dstIdx = c * INPUT_SIZE * INPUT_SIZE + h * INPUT_SIZE + w;
        float32Data[dstIdx] = data[srcIdx] / 255.0;
      }
    }
  }

  // Store padding info for coordinate transformation
  const paddingInfo = {
    originalSize: [origW, origH],
    scaledSize: [newW, newH],
    padW,
    padH,
    scale
  };

  return {
    tensor: new ort.Tensor("float32", float32Data, [1, 3, INPUT_SIZE, INPUT_SIZE]),
    paddingInfo
  };
}

/**
 * Convert box coordinates from letterbox space (640x640) to original image space
 * (like _inverse_letterbox_boxes in Python)
 */
function inverseLetterboxBoxes(boxes, origShape, letterboxSize = 640) {
  const [hOrig, wOrig] = origShape;
  const scale = Math.min(letterboxSize / wOrig, letterboxSize / hOrig);
  const newW = wOrig * scale;
  const newH = hOrig * scale;
  const padLeft = (letterboxSize - newW) / 2;
  const padTop = (letterboxSize - newH) / 2;
  
  const out = boxes.map(box => {
    const [x1, y1, x2, y2] = box;
    return [
      (x1 - padLeft) / scale,
      (y1 - padTop) / scale,
      (x2 - padLeft) / scale,
      (y2 - padTop) / scale
    ];
  });
  
  return out;
}

/**
 * Calculate IoU (Intersection over Union) between two boxes
 */
function calculateIoU(box1, box2) {
  const [x1_1, y1_1, x2_1, y2_1] = box1;
  const [x1_2, y1_2, x2_2, y2_2] = box2;
  
  const x1_inter = Math.max(x1_1, x1_2);
  const y1_inter = Math.max(y1_1, y1_2);
  const x2_inter = Math.min(x2_1, x2_2);
  const y2_inter = Math.min(y2_1, y2_2);
  
  if (x2_inter <= x1_inter || y2_inter <= y1_inter) {
    return 0;
  }
  
  const interArea = (x2_inter - x1_inter) * (y2_inter - y1_inter);
  const box1Area = (x2_1 - x1_1) * (y2_1 - y1_1);
  const box2Area = (x2_2 - x1_2) * (y2_2 - y1_2);
  const unionArea = box1Area + box2Area - interArea;
  
  return interArea / unionArea;
}

/**
 * Apply Non-Maximum Suppression (NMS) to filter overlapping boxes
 */
function applyNMS(detections, iouThreshold = 0.45) {
  if (detections.length === 0) return [];
  
  // Sort by confidence (highest first)
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  
  while (sorted.length > 0) {
    // Take the highest confidence box
    const current = sorted.shift();
    kept.push(current);
    
    // Remove boxes with high IoU overlap
    for (let i = sorted.length - 1; i >= 0; i--) {
      const iou = calculateIoU(current.bbox, sorted[i].bbox);
      if (iou > iouThreshold) {
        sorted.splice(i, 1);
      }
    }
  }
  
  return kept;
}

/**
 * Process YOLO ONNX output to get detections
 * Output format: [1, 5, 8400] where coordinates are absolute (not normalized)
 */
function processYoloOutput(output, confidenceThreshold = CONFIDENCE_THRESHOLD) {
  const data = output.data;
  const dims = output.dims;
  
  const detections = [];
  let count = 0;

  if (dims.length === 3) {
    const [batch, dim1, dim2] = dims;
    
    // Determine format: [1, 5, 8400] vs [1, 8400, 5]
    let numAnchors, numValues;
    let isTransposed = false;
    
    if (dim1 === 5 && dim2 === 8400) {
      // Format: [1, 5, 8400] - transposed format
      numAnchors = dim2; // 8400
      numValues = dim1;  // 5
      isTransposed = true;
    } else if (dim1 === 8400 && dim2 >= 4) {
      // Format: [1, 8400, 4+classes] - standard format
      numAnchors = dim1; // 8400
      numValues = dim2;  // 4+classes
      isTransposed = false;
    } else {
      numAnchors = dim1;
      numValues = dim2;
    }
    
    // Process all anchors
    for (let anchor = 0; anchor < numAnchors; anchor++) {
      let x_center, y_center, width, height, classConf;
      
      if (isTransposed) {
        // Format: [1, 5, 8400] - transposed
        x_center = data[0 * numAnchors + anchor];
        y_center = data[1 * numAnchors + anchor];
        width = data[2 * numAnchors + anchor];
        height = data[3 * numAnchors + anchor];
        classConf = data[4 * numAnchors + anchor];
      } else {
        // Format: [1, 8400, 4+classes] - standard
        const offset = anchor * numValues;
        x_center = data[offset + 0];
        y_center = data[offset + 1];
        width = data[offset + 2];
        height = data[offset + 3];
        
        // Get max class confidence (if multiple classes)
        if (numValues > 5) {
          let maxConf = 0;
          for (let c = 4; c < numValues; c++) {
            const conf = data[offset + c];
            if (conf > maxConf) {
              maxConf = conf;
            }
          }
          classConf = maxConf;
        } else {
          classConf = data[offset + 4] || 0;
        }
      }
      
      // Check if confidence is above threshold
      if (classConf > confidenceThreshold) {
        // Coordinates are absolute (already in letterbox space 0-640)
        // Convert center/wh to x1,y1,x2,y2
        const x1 = x_center - width / 2;
        const y1 = y_center - height / 2;
        const x2 = x_center + width / 2;
        const y2 = y_center + height / 2;
        
        // Validate box
        if (x2 > x1 && y2 > y1 && x1 >= 0 && y1 >= 0 && x2 <= INPUT_SIZE && y2 <= INPUT_SIZE) {
          detections.push({
            class: CLASS_NAMES[0] || 'mechanical_tool',
            confidence: Math.round(classConf * 1000) / 1000,
            bbox: [x1, y1, x2, y2]
          });
        }
      }
    }
    
    // Apply NMS to filter overlapping boxes (like ultralytics YOLO does)
    const nmsDetections = applyNMS(detections, 0.45);
    count = nmsDetections.length;
    
    return { count, detections: nmsDetections };
  }

  return { count, detections };
}

/**
 * Analyze a single frame
 */
async function analyzeFrame(imagePath, originalImagePath = null) {
  try {
    const model = await loadModel();
    
    // Preprocess image (returns tensor + padding info)
    const preprocessResult = await preprocessImage(imagePath);
    
    if (!preprocessResult || !preprocessResult.tensor || !preprocessResult.paddingInfo) {
      throw new Error("Preprocessing failed - invalid result structure");
    }
    
    const { tensor, paddingInfo } = preprocessResult;
    
    if (!paddingInfo.originalSize || paddingInfo.originalSize.length < 2) {
      throw new Error(`Invalid paddingInfo.originalSize: ${JSON.stringify(paddingInfo)}`);
    }
    
    // Run inference
    const feeds = { [model.inputNames[0]]: tensor };
    const results = await model.run(feeds);
    
    // Get output tensor
    const output = results[model.outputNames[0]];
    
    if (!output || !output.dims) {
      throw new Error("Invalid model output");
    }
    
    // Process detections (bboxes are in letterbox space 0-640)
    const { count, detections } = processYoloOutput(output);
    
    // Transform bboxes from letterbox space to original image space
    const origShape = [paddingInfo.originalSize[1], paddingInfo.originalSize[0]]; // [height, width]
    const transformedDetections = detections.map(det => {
      if (!det.bbox || det.bbox.length < 4) {
        return det; // Skip invalid bboxes
      }
      const transformedBoxes = inverseLetterboxBoxes([det.bbox], origShape, INPUT_SIZE);
      return {
        ...det,
        bbox: transformedBoxes[0] // Get first (and only) transformed box
      };
    });
    
    // Count by class
    const counts = {};
    transformedDetections.forEach(det => {
      counts[det.class] = (counts[det.class] || 0) + 1;
    });
    
    // Log total detections for this frame
    console.log(`   Total detections in this frame: ${count}`);
    
    return {
      total_count: count,
      counts: counts,
      detections: transformedDetections,
      originalImagePath: originalImagePath || imagePath
    };
  } catch (error) {
    console.error(`Frame analysis error: ${error.message}`);
    return {
      total_count: 0,
      counts: {},
      detections: [],
      error: error.message,
      originalImagePath: originalImagePath || imagePath
    };
  }
}

/**
 * Analyze a video file
 */
export async function analyzeVideo(videoPath, options = {}) {
  const fps = options.fps || 1;
  
  console.log(`🤖 Starting AI analysis: ${videoPath}`);
  console.log(`   Using model: ${MODEL_PATH}`);
  
  if (!fs.existsSync(videoPath)) {
    throw new Error(`Video file not found: ${videoPath}`);
  }
  
  const videoName = path.basename(videoPath, path.extname(videoPath));
  const framesDir = path.join(__dirname, "temp_frames", videoName);
  
  try {
    const framePaths = await extractFrames(videoPath, framesDir, fps);
    
    if (framePaths.length === 0) {
      throw new Error("No frames extracted from video");
    }
    
    // Create frames directory in camera folder (same as video)
    const videoDir = path.dirname(videoPath);
    const annotatedFramesDir = path.join(videoDir, "annotated_frames");
    if (!fs.existsSync(annotatedFramesDir)) {
      fs.mkdirSync(annotatedFramesDir, { recursive: true });
    }
    
    const results = {
      video: videoPath,
      model: MODEL_PATH,
      fps_analyzed: fps,
      total_frames: framePaths.length,
      frames: []
    };
    
    console.log(`🔍 Analyzing ${framePaths.length} frames...`);
    
    for (let i = 0; i < framePaths.length; i++) {
      const framePath = framePaths[i];
      const frameNumber = i + 1;
      
      const analysis = await analyzeFrame(framePath, framePath);
      
      // Save annotated frame with bounding boxes
      const annotatedFramePath = path.join(annotatedFramesDir, `frame_${String(frameNumber).padStart(4, '0')}.jpg`);
      if (analysis.detections && analysis.detections.length > 0) {
        await drawBoundingBoxes(framePath, analysis.detections, annotatedFramePath);
      } else {
        // No detections, just copy original
        fs.copyFileSync(framePath, annotatedFramePath);
      }
      
      results.frames.push({
        frame: frameNumber,
        timestamp: Math.round((frameNumber / fps) * 1000) / 1000,
        annotated_frame: annotatedFramePath,
        ...analysis
      });
    }
    
    // Summary
    const allCounts = results.frames.map(f => f.total_count);
    results.summary = {
      min_count: allCounts.length ? Math.min(...allCounts) : 0,
      max_count: allCounts.length ? Math.max(...allCounts) : 0,
      avg_count: allCounts.length ? Math.round((allCounts.reduce((a, b) => a + b, 0) / allCounts.length) * 100) / 100 : 0,
      total_detections: allCounts.reduce((a, b) => a + b, 0)
    };
    
    // Save results
    const jsonPath = videoPath.replace(/\.[^.]+$/, '.json');
    fs.writeFileSync(jsonPath, JSON.stringify(results, null, 2));
    
    console.log(`✅ Analysis complete!`);
    console.log(`   Frames analyzed: ${results.total_frames}`);
    console.log(`   Results saved to: ${jsonPath}`);
    console.log(`   Summary: min=${results.summary.min_count}, max=${results.summary.max_count}, avg=${results.summary.avg_count}`);
    
    // Cleanup temp frames
    fs.rmSync(framesDir, { recursive: true, force: true });
    
    return {
      success: true,
      videoPath,
      resultsPath: jsonPath,
      results
    };
    
  } catch (error) {
    if (fs.existsSync(framesDir)) {
      fs.rmSync(framesDir, { recursive: true, force: true });
    }
    throw error;
  }
}

/**
 * Analyze video and notify client via socket
 */
export async function analyzeAndNotify(videoPath, socket, options = {}) {
  try {
    const result = await analyzeVideo(videoPath, options);
    
    if (socket && socket.connected) {
      socket.emit("analysis-complete", {
        video: result.videoPath,
        results: result.resultsPath,
        summary: result.results?.summary || null,
        frameCount: result.results?.frames?.length || 0
      });
    }
    
    return result;
  } catch (error) {
    console.error("Analysis error:", error.message);
    
    if (socket && socket.connected) {
      socket.emit("analysis-error", {
        video: videoPath,
        error: error.message
      });
    }
    
    throw error;
  }
}

/**
 * Get analysis results for a video
 */
export function getAnalysisResults(videoPath) {
  const jsonPath = videoPath.replace(/\.[^.]+$/, '.json');
  
  if (!fs.existsSync(jsonPath)) {
    return null;
  }
  
  try {
    return JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
  } catch (e) {
    return null;
  }
}

/**
 * Get frame-by-frame counts
 */
export function getFrameCounts(videoPath) {
  const results = getAnalysisResults(videoPath);
  
  if (!results || !results.frames) {
    return [];
  }
  
  return results.frames.map(f => ({
    frame: f.frame,
    timestamp: f.timestamp,
    count: f.total_count,
    counts: f.counts
  }));
}

/**
 * Analyze frame buffer directly - optimized for real-time
 */
async function analyzeFrameBuffer(frameBuffer, model, cameraId) {
  const tempDir = path.join(__dirname, "temp_frames");
  if (!fs.existsSync(tempDir)) {
    fs.mkdirSync(tempDir, { recursive: true });
  }
  
  const tempPath = path.join(tempDir, `${cameraId}_${Date.now()}_${Math.random().toString(36).substr(2, 9)}.jpg`);
  
  try {
    fs.writeFileSync(tempPath, frameBuffer);
    
    const preprocessResult = await preprocessImage(tempPath);
    const { tensor, paddingInfo } = preprocessResult;
    
    const feeds = { [model.inputNames[0]]: tensor };
    const results = await model.run(feeds);
    const output = results[model.outputNames[0]];
    
    const { count, detections } = processYoloOutput(output);
    
    const origShape = [paddingInfo.originalSize[1], paddingInfo.originalSize[0]];
    const transformedDetections = detections.map(det => {
      if (!det.bbox || det.bbox.length < 4) return det;
      const transformedBoxes = inverseLetterboxBoxes([det.bbox], origShape, INPUT_SIZE);
      return { ...det, bbox: transformedBoxes[0] };
    });
    
    return {
      total_count: count,
      detections: transformedDetections
    };
  } finally {
    // Clean up immediately
    try {
      fs.unlinkSync(tempPath);
    } catch (e) {
      // Ignore cleanup errors
    }
  }
}

/**
 * Real-time stream analyzer - processes frames from pipe and sends counts
 */
export async function analyzeStreamRealtime(ffmpegProcess, socket, cameraId, options = {}) {
  const model = await loadModel();
  
  let frameCount = 0;
  let buffer = Buffer.alloc(0);
  let processingQueue = [];
  const MAX_CONCURRENT = 3; // Process 3 frames in parallel
  let activeProcessing = 0;
  
  const jpegStart = Buffer.from([0xFF, 0xD8]);
  const jpegEnd = Buffer.from([0xFF, 0xD9]);
  
  // Process queue with concurrency control
  async function processQueue() {
    while (processingQueue.length > 0 && activeProcessing < MAX_CONCURRENT) {
      const frameData = processingQueue.shift();
      if (!frameData) break;
      
      activeProcessing++;
      
      // Process frame (non-blocking)
      analyzeFrameBuffer(frameData.buffer, model, cameraId)
        .then(analysis => {
          frameCount = frameData.frameNumber;
          
          // Send count with cameraId
          if (socket && socket.connected) {
            socket.emit("frame-detection", {
              cameraId: cameraId,
              frame: frameCount,
              count: analysis.total_count,
              timestamp: Date.now()
            });
          }
          
          console.log(`   [${cameraId}] Frame ${frameCount}: ${analysis.total_count} objects`);
        })
        .catch(err => {
          console.error(`[${cameraId}] Frame ${frameData.frameNumber} error:`, err.message);
        })
        .finally(() => {
          activeProcessing--;
          // Process next in queue
          setImmediate(() => processQueue());
        });
    }
  }
  
  return new Promise((resolve, reject) => {
    let frameNumber = 0;
    
    ffmpegProcess.stdout.on('data', async (chunk) => {
      buffer = Buffer.concat([buffer, chunk]);
      
      // Find JPEG frames in buffer
      let startIdx = buffer.indexOf(jpegStart);
      
      while (startIdx !== -1) {
        const endIdx = buffer.indexOf(jpegEnd, startIdx);
        
        if (endIdx !== -1) {
          // Extract complete JPEG frame
          const frameBuffer = buffer.slice(startIdx, endIdx + 2);
          buffer = buffer.slice(endIdx + 2);
          
          frameNumber++;
          
          // Add to processing queue (process EVERY frame)
          processingQueue.push({
            frameNumber,
            buffer: frameBuffer
          });
          
          // Trigger queue processing
          processQueue();
          
          startIdx = buffer.indexOf(jpegStart);
        } else {
          break; // Wait for more data
        }
      }
    });
    
    ffmpegProcess.on('close', () => {
      // Wait for all processing to complete
      const waitForCompletion = setInterval(() => {
        if (processingQueue.length === 0 && activeProcessing === 0) {
          clearInterval(waitForCompletion);
          resolve();
        }
      }, 100);
    });
    
    ffmpegProcess.on('error', reject);
  });
}
