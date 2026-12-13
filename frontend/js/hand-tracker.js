import { FilesetResolver, HandLandmarker } from "../vendor/tasks-vision/vision_bundle.mjs";
import { HAND_CONNECTIONS } from "./config.js";

/**
 * Thin wrapper around MediaPipe's HandLandmarker (Tasks API).
 * Mirrors cvzone's HandDetector: one hand, video mode, 21 landmarks.
 */
export class HandTracker {
  constructor(landmarker) {
    this.landmarker = landmarker;
    this.lastTimestamp = 0;
  }

  static async create() {
    const wasmPath = new URL("../vendor/tasks-vision/wasm", import.meta.url).href;
    const modelPath = new URL("../models/hand_landmarker.task", import.meta.url).href;
    const fileset = await FilesetResolver.forVisionTasks(wasmPath);

    const options = {
      baseOptions: {
        modelAssetPath: modelPath,
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    };

    let landmarker;
    try {
      landmarker = await HandLandmarker.createFromOptions(fileset, options);
    } catch (error) {
      console.warn("GPU delegate unavailable, falling back to CPU.", error);
      options.baseOptions.delegate = "CPU";
      landmarker = await HandLandmarker.createFromOptions(fileset, options);
    }

    return new HandTracker(landmarker);
  }

  /**
   * Detect a hand in a video frame or still image.
   * Reuses VIDEO mode for both so a single landmarker instance is enough.
   * @param {HTMLCanvasElement|HTMLVideoElement|HTMLImageElement} source
   * @param {number} [timestamp] monotonic milliseconds
   * @returns {Array<{x:number,y:number}>|null} landmarks in source pixel space
   */
  detect(source, timestamp = performance.now()) {
    // MediaPipe requires strictly increasing timestamps.
    const ts = Math.max(Math.round(timestamp), this.lastTimestamp + 1);
    this.lastTimestamp = ts;

    let result;
    try {
      result = this.landmarker.detectForVideo(source, ts);
    } catch (error) {
      console.error("Hand detection failed:", error);
      return null;
    }

    const normalized = result?.landmarks?.[0];
    if (!normalized || normalized.length === 0) return null;

    const width = source.videoWidth || source.naturalWidth || source.width;
    const height = source.videoHeight || source.naturalHeight || source.height;

    return normalized.map((point) => ({
      x: point.x * width,
      y: point.y * height,
      z: point.z || 0,
    }));
  }

  close() {
    try {
      this.landmarker.close();
    } catch (error) {
      console.warn("Could not close hand landmarker:", error);
    }
  }
}

export { HAND_CONNECTIONS };

/**
 * Bounding box from landmarks, matching cvzone's min/max landmark bbox.
 * @param {Array<{x:number,y:number}>} landmarks
 */
export function boundingBoxFromLandmarks(landmarks) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const point of landmarks) {
    if (point.x < minX) minX = point.x;
    if (point.y < minY) minY = point.y;
    if (point.x > maxX) maxX = point.x;
    if (point.y > maxY) maxY = point.y;
  }

  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return null;

  return {
    x: minX,
    y: minY,
    w: Math.max(1, maxX - minX),
    h: Math.max(1, maxY - minY),
    centerX: (minX + maxX) / 2,
    centerY: (minY + maxY) / 2,
  };
}
