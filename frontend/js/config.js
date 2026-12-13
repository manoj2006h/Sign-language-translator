/**
 * Shared configuration for the in-browser sign language detector.
 *
 * The values below mirror the original Python demo:
 *   - MediaPipe HandLandmarker (cvzone HandDetector)
 *   - 20 px padding around the hand bounding box
 *   - white 300 x 300 padded crop
 *   - 224 x 224 model input
 *   - pixels normalized as (value / 127) - 1
 */

export const SIGNS = [
  { key: "Hello", label: "Hello", emoji: "👋" },
  { key: "Iloveyou", label: "I love you", emoji: "🤟" },
  { key: "No", label: "No", emoji: "🙅" },
  { key: "Please", label: "Please", emoji: "🙏" },
  { key: "Thankyou", label: "Thank you", emoji: "🤲" },
  { key: "Yes", label: "Yes", emoji: "👍" },
];

export const PIPELINE = {
  /** cvzone's offset = 20 */
  cropPadding: 20,
  /** imgSize = 300 in test.py / datacollection.py */
  paddedSize: 300,
  /** Teachable Machine / cvzone model input */
  modelSize: 224,
  /** cvzone: (pixel / 127) - 1 */
  normalizeDivisor: 127,
};

/** Number of recent predictions averaged together to reduce flicker. */
export const SMOOTHING_WINDOW = 8;

/** Classification is capped at this rate to keep the page responsive. */
export const CLASSIFY_INTERVAL_MS = 80;

/** Hand detection is capped at this rate. */
export const DETECT_INTERVAL_MS = 33;

export const DEFAULT_SETTINGS = {
  mirror: true,
  showLandmarks: true,
  autoAdd: true,
  confidenceThreshold: 0.65,
  holdMs: 700,
  deviceId: "",
};

export const STORAGE_KEY = "signlens.settings.v1";
export const MAX_MESSAGE_WORDS = 40;

/** Standard MediaPipe 21-point hand connections. */
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export const FINGERTIPS = new Set([4, 8, 12, 16, 20]);
