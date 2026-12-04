// Rastreamento da mão com o MediaPipe Tasks Vision (HandLandmarker).
//
// O MediaPipe fica FORA do núcleo de ML do projeto: ele só entrega os 21 pontos
// da mão em cada quadro da webcam. Quem decide o que foi desenhado é o
// classificador próprio (src/core). A biblioteca é carregada do CDN na hora,
// então não há dependência instalada; a versão fica fixada para o
// comportamento não mudar sem aviso.

import type { Landmark } from "./pinch";

const VERSION = "0.10.14";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export interface HandTracker {
  /** Pontos da mão no quadro atual do vídeo, ou null se não houver mão. */
  detect(video: HTMLVideoElement, timeMs: number): Landmark[] | null;
}

interface VisionModule {
  FilesetResolver: { forVisionTasks(path: string): Promise<unknown> };
  HandLandmarker: {
    createFromOptions(fileset: unknown, options: unknown): Promise<{
      detectForVideo(video: HTMLVideoElement, time: number): { landmarks: Landmark[][] };
    }>;
  };
}

// import() com argumento variável: o empacotador do Bun não tenta embutir o
// módulo do CDN, o navegador o baixa em tempo de execução.
const loadModule = (url: string) => import(url) as Promise<VisionModule>;

export async function createHandTracker(): Promise<HandTracker> {
  const vision = await loadModule(`${CDN}/vision_bundle.mjs`);
  const fileset = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
  const create = (delegate: "GPU" | "CPU") =>
    vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  // GPU quando houver; se o navegador não suportar, cai para CPU.
  const landmarker = await create("GPU").catch(() => create("CPU"));
  let lastTime = -1;
  return {
    detect(video, timeMs) {
      // O MediaPipe exige carimbos de tempo estritamente crescentes.
      const t = timeMs <= lastTime ? lastTime + 1 : timeMs;
      lastTime = t;
      return landmarker.detectForVideo(video, t).landmarks[0] ?? null;
    },
  };
}

/** Conexões entre os 21 pontos, para desenhar o "esqueleto" da mão. */
export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
