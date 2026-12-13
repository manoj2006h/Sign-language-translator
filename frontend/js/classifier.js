import { PIPELINE, SIGNS } from "./config.js";

/**
 * Runs the converted Teachable Machine Keras model in the browser.
 *
 * Pre-processing intentionally reproduces test.py + cvzone.Classifier:
 *   crop = frame[y-20 : y+h+20, x-20 : x+w+20]
 *   pad the crop on a white 300 x 300 canvas based on the raw bbox aspect ratio
 *   resize to 224 x 224
 *   normalize (pixel / 127) - 1
 */
export class SignClassifier {
  constructor() {
    this.model = null;
    this.ready = false;

    this.paddedCanvas = document.createElement("canvas");
    this.paddedCanvas.width = PIPELINE.paddedSize;
    this.paddedCanvas.height = PIPELINE.paddedSize;
    this.paddedCtx = this.paddedCanvas.getContext("2d");

    this.inputCanvas = document.createElement("canvas");
    this.inputCanvas.width = PIPELINE.modelSize;
    this.inputCanvas.height = PIPELINE.modelSize;
    this.inputCtx = this.inputCanvas.getContext("2d", { willReadFrequently: true });
  }

  async load(url = new URL("../model/model.json", import.meta.url).href) {
    if (!window.tf) throw new Error("TensorFlow.js failed to load.");
    this.model = await window.tf.loadLayersModel(url);
    this.ready = true;
    await this.warmUp();
    return this;
  }

  /** Compile the WebGL kernels before the first real frame. */
  async warmUp() {
    try {
      const input = window.tf.zeros([1, PIPELINE.modelSize, PIPELINE.modelSize, 3]);
      const output = this.model.predict(input);
      await output.data();
      input.dispose();
      output.dispose();
    } catch (error) {
      console.warn("Model warm-up failed (continuing anyway):", error);
    }
  }

  /**
   * Build the white-padded 300x300 crop, exactly like the Python pipeline.
   * @param {HTMLCanvasElement} source
   * @param {{x:number,y:number,w:number,h:number}} bbox
   * @returns {boolean} true when a valid crop was drawn
   */
  buildInput(source, bbox) {
    const pad = PIPELINE.cropPadding;
    const size = PIPELINE.paddedSize;

    const cropX = bbox.x - pad;
    const cropY = bbox.y - pad;
    const cropW = bbox.w + pad * 2;
    const cropH = bbox.h + pad * 2;

    const sx = Math.max(0, cropX);
    const sy = Math.max(0, cropY);
    const ex = Math.min(source.width, cropX + cropW);
    const ey = Math.min(source.height, cropY + cropH);
    const sw = ex - sx;
    const sh = ey - sy;

    if (sw <= 1 || sh <= 1) return false;

    this.paddedCtx.fillStyle = "#ffffff";
    this.paddedCtx.fillRect(0, 0, size, size);

    const aspectRatio = bbox.h / Math.max(bbox.w, 1);

    if (aspectRatio > 1) {
      // Tall hand: fit to the height, center horizontally, white side bars.
      const k = size / Math.max(bbox.h, 1);
      const wCal = Math.min(size, Math.ceil(k * bbox.w));
      const wGap = Math.ceil((size - wCal) / 2);
      this.paddedCtx.drawImage(source, sx, sy, sw, sh, wGap, 0, wCal, size);
    } else {
      // Wide hand: fit to the width, center vertically, white top/bottom bars.
      const k = size / Math.max(bbox.w, 1);
      const hCal = Math.min(size, Math.ceil(k * bbox.h));
      const hGap = Math.ceil((size - hCal) / 2);
      this.paddedCtx.drawImage(source, sx, sy, sw, sh, 0, hGap, size, hCal);
    }

    this.inputCtx.imageSmoothingEnabled = true;
    this.inputCtx.imageSmoothingQuality = "high";
    this.inputCtx.clearRect(0, 0, PIPELINE.modelSize, PIPELINE.modelSize);
    this.inputCtx.drawImage(
      this.paddedCanvas,
      0, 0, size, size,
      0, 0, PIPELINE.modelSize, PIPELINE.modelSize,
    );

    return true;
  }

  /**
   * Classify an image that is already a pre-processed 300x300 white-padded crop,
   * such as the bundled training samples. It is resized directly to 224x224
   * instead of being hand-detected and cropped a second time.
   * @param {HTMLImageElement|HTMLCanvasElement} source
   */
  async predictPrepared(source) {
    if (!this.ready) return null;

    const width = source.naturalWidth || source.width;
    const height = source.naturalHeight || source.height;
    if (!width || !height) return null;

    this.inputCtx.imageSmoothingEnabled = true;
    this.inputCtx.imageSmoothingQuality = "high";
    this.inputCtx.fillStyle = "#ffffff";
    this.inputCtx.fillRect(0, 0, PIPELINE.modelSize, PIPELINE.modelSize);
    this.inputCtx.drawImage(
      source,
      0, 0, width, height,
      0, 0, PIPELINE.modelSize, PIPELINE.modelSize,
    );

    return this.runInference();
  }

  /**
   * @param {HTMLCanvasElement} source canvas containing the camera frame / photo
   * @param {{x:number,y:number,w:number,h:number}} bbox hand box in source pixels
   * @returns {Promise<{probabilities:number[], index:number, confidence:number}|null>}
   */
  async predict(source, bbox) {
    if (!this.ready || !bbox) return null;

    const drawn = this.buildInput(source, bbox);
    if (!drawn) return null;

    return this.runInference();
  }

  /** Run the model against the current 224x224 input canvas. */
  async runInference() {
    // Safety for a canvas that the browser refuses to decode.
    if (this.inputCanvas.width === 0) return null;

    const tf = window.tf;
    let input;
    let output;
    try {
      input = tf.tidy(() => {
        const image = tf.browser.fromPixels(this.inputCanvas).toFloat();
        const normalized = image.div(PIPELINE.normalizeDivisor).sub(1);
        return normalized.expandDims(0);
      });

      output = this.model.predict(input);
      const raw = await output.data();

      const probabilities = Array.from(raw, (value) => {
        if (!Number.isFinite(value)) return 0;
        return Math.min(1, Math.max(0, value));
      });

      let index = 0;
      let confidence = probabilities[0] ?? 0;
      for (let i = 1; i < probabilities.length; i += 1) {
        if (probabilities[i] > confidence) {
          confidence = probabilities[i];
          index = i;
        }
      }

      return {
        probabilities,
        index,
        confidence,
        label: SIGNS[index]?.label ?? "Unknown",
      };
    } catch (error) {
      console.error("Prediction failed:", error);
      return null;
    } finally {
      input?.dispose();
      output?.dispose();
    }
  }

  dispose() {
    try {
      this.model?.dispose();
    } catch (error) {
      console.warn("Could not dispose classifier:", error);
    }
    this.model = null;
    this.ready = false;
  }
}
