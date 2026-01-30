import sharp from "sharp";
import { spawn } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Path to your PyTorch model (.pt file)
const MODEL_PATH = path.join(__dirname, "../aimodels/best_006.pt");

// Path to Python inference script
const PYTHON_SCRIPT = path.join(__dirname, "yolo_inference.py");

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
 * Run YOLO inference on a single frame using Python script
 */
function runYoloInference(imagePath) {
  return new Promise((resolve, reject) => {
    // Use Anaconda Python if available, otherwise fall back to system python3
    const pythonCmd = fs.existsSync("/opt/anaconda3/bin/python3") 
      ? "/opt/anaconda3/bin/python3" 
      : "python3";
    
    const python = spawn(pythonCmd, [PYTHON_SCRIPT, imagePath, MODEL_PATH]);
    
    let stdout = "";
    let stderr = "";
    
    python.stdout.on("data", (data) => {
      stdout += data.toString();
    });
    
    python.stderr.on("data", (data) => {
      stderr += data.toString();
    });
    
    python.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed with code ${code}: ${stderr || stdout}`));
        return;
      }
      
      try {
        const result = JSON.parse(stdout);
        if (result.error) {
          reject(new Error(result.error));
        } else {
          resolve(result);
        }
      } catch (e) {
        reject(new Error(`Failed to parse Python output: ${e.message}\nOutput: ${stdout}`));
      }
    });
    
    python.on("error", (err) => {
      reject(new Error(`Failed to spawn Python process: ${err.message}`));
    });
  });
}

/**
 * Analyze a single frame
 */
async function analyzeFrame(imagePath, originalImagePath = null) {
  try {
    // Call Python script for YOLO inference
    const result = await runYoloInference(imagePath);
    
    if (!result.success) {
      throw new Error(result.error || "Inference failed");
    }
    
    // Count by class
    const counts = {};
    result.detections.forEach(det => {
      counts[det.class] = (counts[det.class] || 0) + 1;
    });
    
    // Log total detections for this frame
    console.log(`   Total detections in this frame: ${result.total_count}`);
    
    return {
      total_count: result.total_count,
      counts: counts,
      detections: result.detections, // Already in original image coordinates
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
