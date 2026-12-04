// Interface web: liga a webcam, a lousa e o classificador.
//
//   webcam ──► MediaPipe (21 pontos da mão) ──► pinça + suavização ──► traço na lousa
//   mouse / toque ─────────────────────────────────────────────────► traço na lousa
//   lousa (traços) ──► preprocess 28×28 ──► MLP ──► probabilidades ──► barras
//
// Um único laço de animação desenha a câmera e a lousa e, no máximo a cada
// 100 ms, pede um palpite novo se o desenho mudou.

import { CLASSES, LABELS, type ShapeClass } from "../core/classes";
import { parseModel, type ShapeMLP } from "../core/model";
import { PREPROCESS, type Point } from "../core/preprocess";
import { BoardState, renderBoard, type Cursor } from "./board";
import { Challenge } from "./challenge";
import { GUESS, Guesser, type Guess } from "./guesser";
import { createHandTracker, HAND_CONNECTIONS, type HandTracker } from "./hand";
import { PINCH_DEFAULTS, PinchDetector, PointSmoother, pinchPoint, pinchRatio, toBoard, type Landmark } from "./pinch";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const COLORS: Record<ShapeClass, string> = { circulo: "#3b82f6", quadrado: "#f59e0b", triangulo: "#a855f7" };
/** Quadros seguidos sem mão antes de encerrar o traço (tolera falhas curtas do rastreamento). */
const LOST_FRAMES = 5;

const boardCanvas = $<HTMLCanvasElement>("board");
const boardCtx = boardCanvas.getContext("2d")!;
const camCanvas = $<HTMLCanvasElement>("cam");
const camCtx = camCanvas.getContext("2d")!;
const preview = $<HTMLCanvasElement>("preview");
const previewCtx = preview.getContext("2d")!;
const video = $<HTMLVideoElement>("video");

const board = new BoardState();
const challenge = new Challenge();
const pinch = new PinchDetector();
const smoother = new PointSmoother();
let guesser: Guesser | null = null;
let tracker: HandTracker | null = null;
let cursor: Cursor | null = null;
let handLost = 0;
let guessCount = 0;
let pointerDrawing = false;

// ---------------------------------------------------------------------------
// Status e barras

function setStatus(text: string, kind: "idle" | "ok" | "warn" | "error"): void {
  const el = $("status");
  el.textContent = text;
  el.dataset.kind = kind;
}

const bars = CLASSES.map((c) => {
  const row = document.createElement("div");
  row.className = "bar";
  row.innerHTML = `<span>${LABELS[c]}</span><span class="track"><span class="fill" style="background:${COLORS[c]}"></span></span><span class="value">–</span>`;
  $("bars").appendChild(row);
  return { row, fill: row.querySelector<HTMLElement>(".fill")!, value: row.querySelector<HTMLElement>(".value")! };
});

function showGuess(g: Guess | null): void {
  const guessEl = $("guess");
  if (!g) {
    guessEl.textContent = "—";
    guessEl.dataset.uncertain = "true";
    $("confidence").textContent = board.isEmpty ? "Comece a desenhar." : "Continue desenhando…";
    bars.forEach((b) => {
      b.fill.style.width = "0";
      b.value.textContent = "–";
      b.row.dataset.best = "false";
    });
    previewCtx.fillStyle = "#fff";
    previewCtx.fillRect(0, 0, preview.width, preview.height);
    return;
  }
  const sure = g.confidence >= GUESS.confident;
  guessEl.textContent = sure ? LABELS[g.best] : `${LABELS[g.best]}?`;
  guessEl.style.color = sure ? COLORS[g.best] : "";
  guessEl.dataset.uncertain = String(!sure);
  $("confidence").textContent = `Confiança ${(g.confidence * 100).toFixed(0)}%${sure ? "" : " · ainda incerto"}`;
  CLASSES.forEach((c, i) => {
    const p = g.probs[i]!;
    bars[i]!.fill.style.width = `${(p * 100).toFixed(1)}%`;
    bars[i]!.value.textContent = `${(p * 100).toFixed(1)}%`;
    bars[i]!.row.dataset.best = String(c === g.best);
  });
  drawPreview(g.pixels);
  $("sMs").textContent = `${g.ms.toFixed(2)} ms`;
}

/** Mostra a imagem 28×28 que a rede recebeu (tinta escura sobre fundo branco). */
function drawPreview(pixels: Float32Array): void {
  const n = PREPROCESS.size;
  const img = previewCtx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const v = Math.round(255 * (1 - pixels[i]!));
    img.data.set([v, v, v, 255], i * 4);
  }
  previewCtx.putImageData(img, 0, 0);
}

function updateGuess(now: number, force = false): void {
  if (!guesser || !guesser.due(board.version, now, force)) return;
  const g = guesser.run(board.strokes, board.version, now);
  $("sInk").textContent = `${Math.round(g?.ink ?? 0)} px`;
  if (g) {
    guessCount++;
    $("sCount").textContent = String(guessCount);
    challenge.record({ ink: g.ink, best: g.best });
  }
  showGuess(g);
  $("boardHint").hidden = !board.isEmpty;
}

// ---------------------------------------------------------------------------
// Lousa: mouse / toque (sempre disponível, inclusive sem câmera)

function boardPoint(e: PointerEvent): Point {
  const r = boardCanvas.getBoundingClientRect();
  return { x: ((e.clientX - r.left) / r.width) * boardCanvas.width, y: ((e.clientY - r.top) / r.height) * boardCanvas.height };
}

boardCanvas.addEventListener("pointerdown", (e) => {
  pointerDrawing = true;
  boardCanvas.setPointerCapture(e.pointerId);
  board.begin(boardPoint(e));
});
boardCanvas.addEventListener("pointermove", (e) => {
  if (pointerDrawing) board.extend(boardPoint(e));
});
const endPointer = () => {
  if (!pointerDrawing) return;
  pointerDrawing = false;
  board.end();
  updateGuess(performance.now(), true);
};
boardCanvas.addEventListener("pointerup", endPointer);
boardCanvas.addEventListener("pointercancel", endPointer);

// ---------------------------------------------------------------------------
// Controles

function clearBoard(): void {
  board.clear();
  challenge.restart();
  updateGuess(performance.now(), true);
}

function undo(): void {
  board.undo();
  updateGuess(performance.now(), true);
}

$("btnClear").addEventListener("click", clearBoard);
$("btnUndo").addEventListener("click", undo);
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (e.key === "c" || e.key === "C") clearBoard();
  else if (e.key === "z" || e.key === "Z") undo();
  else if (e.key === "Enter" && !$<HTMLButtonElement>("btnCheck").disabled) checkChallenge();
});

const sens = $<HTMLInputElement>("sens");
sens.addEventListener("input", () => {
  pinch.on = Number(sens.value);
  $("sensOut").textContent = pinch.on.toFixed(2);
});
sens.value = String(PINCH_DEFAULTS.on);

// ---------------------------------------------------------------------------
// Desafio

$("btnChallenge").addEventListener("click", () => {
  const target = challenge.next();
  board.clear();
  updateGuess(performance.now(), true);
  $("target").innerHTML = `Desenhe um <b class="big" style="color:${COLORS[target]}">${LABELS[target]}</b>`;
  $("result").textContent = "";
  $<HTMLButtonElement>("btnCheck").disabled = false;
});

function checkChallenge(): void {
  const a = challenge.check();
  if (!a) return;
  const result = $("result");
  result.dataset.ok = String(a.correct);
  if (a.correct) {
    result.textContent = `Acertou! O palpite ficou em ${LABELS[a.target]} a partir de ${Math.round(a.settledAt! * 100)}% do traço.`;
  } else {
    result.textContent = a.final ? `Errou: a rede achou que era ${LABELS[a.final]}.` : "Nada desenhado ainda.";
  }
  const s = challenge.score;
  $("score").textContent =
    `Placar: ${s.hits} de ${s.total}` + (s.meanSettled === null ? "" : ` · acerto estável, em média, com ${Math.round(s.meanSettled * 100)}% do traço`);
  $<HTMLButtonElement>("btnCheck").disabled = true;
  $("target").innerHTML = "Clique em <b>Novo desafio</b> para a próxima forma.";
}
$("btnCheck").addEventListener("click", checkChallenge);

// ---------------------------------------------------------------------------
// Câmera e mão

async function startCamera(): Promise<void> {
  const button = $<HTMLButtonElement>("btnCamera");
  const message = $("camMessage");
  button.disabled = true;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    message.textContent = "O navegador só libera a câmera em https ou em http://localhost. Abra o app por http://localhost:3000.";
    button.disabled = false;
    return;
  }
  try {
    message.textContent = "Pedindo permissão para usar a câmera…";
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    message.textContent = "Carregando o detector de mãos (MediaPipe)…";
    tracker = await createHandTracker();
    $("camOverlay").hidden = true;
    $("mode").textContent = "Modo: mão (pinça) · mouse continua ativo";
    setStatus("Câmera ativa", "ok");
  } catch (err) {
    const name = (err as { name?: string }).name;
    message.textContent =
      name === "NotAllowedError"
        ? "Permissão da câmera negada. Libere a câmera no ícone de cadeado da barra de endereço e tente de novo, ou use o mouse."
        : name === "NotFoundError"
          ? "Nenhuma câmera encontrada. Você pode desenhar com o mouse ou o dedo na lousa."
          : video.srcObject
            ? "Não foi possível carregar o detector de mãos (precisa de internet na primeira vez). Use o mouse na lousa."
            : `Não foi possível abrir a câmera (${name ?? "erro desconhecido"}). Use o mouse na lousa.`;
    setStatus("Sem câmera · modo mouse", "warn");
    button.disabled = false;
  }
}
$("btnCamera").addEventListener("click", startCamera);

function renderCamera(landmarks: Landmark[] | null, active: boolean): void {
  const { width: w, height: h } = camCanvas;
  camCtx.save();
  camCtx.translate(w, 0);
  camCtx.scale(-1, 1); // espelho: mexer a mão para a direita move para a direita na tela
  camCtx.drawImage(video, 0, 0, w, h);
  camCtx.restore();

  // Região da câmera que é mapeada para a lousa inteira.
  const m = PINCH_DEFAULTS.margin;
  camCtx.strokeStyle = "rgba(255,255,255,0.35)";
  camCtx.setLineDash([6, 6]);
  camCtx.lineWidth = 1.5;
  camCtx.strokeRect(m * w, m * h, (1 - 2 * m) * w, (1 - 2 * m) * h);
  camCtx.setLineDash([]);

  if (!landmarks) return;
  const P = (l: Landmark) => [(1 - l.x) * w, l.y * h] as const;
  camCtx.strokeStyle = "rgba(255,255,255,0.75)";
  camCtx.lineWidth = 2;
  for (const [a, b] of HAND_CONNECTIONS) {
    const [ax, ay] = P(landmarks[a]!), [bx, by] = P(landmarks[b]!);
    camCtx.beginPath();
    camCtx.moveTo(ax, ay);
    camCtx.lineTo(bx, by);
    camCtx.stroke();
  }
  for (const l of landmarks) {
    const [x, y] = P(l);
    camCtx.fillStyle = "#e5e7eb";
    camCtx.fillRect(x - 2, y - 2, 4, 4);
  }
  const [px, py] = P(pinchPoint(landmarks));
  camCtx.beginPath();
  camCtx.arc(px, py, active ? 10 : 7, 0, 2 * Math.PI);
  camCtx.fillStyle = active ? "rgba(34,197,94,0.9)" : "rgba(156,163,175,0.8)";
  camCtx.fill();
}

function handFrame(now: number): void {
  if (!tracker || video.readyState < 2) return;
  const landmarks = tracker.detect(video, now);
  if (!landmarks) {
    renderCamera(null, false);
    if (++handLost >= LOST_FRAMES) {
      if (pinch.active && board.drawing) {
        board.end();
        updateGuess(now, true);
      }
      pinch.reset();
      smoother.reset();
      cursor = null;
      setPinchUi(null, false);
    }
    return;
  }
  handLost = 0;
  const ratio = pinchRatio(landmarks);
  const wasActive = pinch.active;
  const active = pinch.update(ratio);
  const p = smoother.update(toBoard(pinchPoint(landmarks), boardCanvas.width, boardCanvas.height));
  cursor = { ...p, active };

  if (active && !wasActive) board.begin(p);
  else if (active) board.extend(p);
  else if (wasActive) {
    board.end();
    updateGuess(now, true);
  }
  renderCamera(landmarks, active);
  setPinchUi(ratio, active);
}

function setPinchUi(ratio: number | null, active: boolean): void {
  $("pinch").dataset.active = String(active);
  $("pinchText").textContent = ratio === null ? "Pinça: sem mão" : active ? "Pinça ativa: desenhando" : "Pinça solta";
  $("ratio").textContent = ratio === null ? "—" : ratio.toFixed(2);
}

// ---------------------------------------------------------------------------
// Laço principal

function frame(now: number): void {
  handFrame(now);
  updateGuess(now);
  renderBoard(boardCtx, board, cursor);
  requestAnimationFrame(frame);
}

async function loadModel(): Promise<ShapeMLP> {
  const res = await fetch("/models/shape-mlp.json");
  if (!res.ok) throw new Error(await res.text());
  const { model, file } = parseModel(await res.text());
  const t = file.training as { bestEpoch?: number };
  $("sModel").textContent = `${file.params.toLocaleString("pt-BR")} pesos · ép. ${t.bestEpoch}`;
  return model;
}

showGuess(null);
loadModel()
  .then((model) => {
    guesser = new Guesser(model);
    setStatus("Modelo carregado · desenhe com o mouse ou ative a câmera", "ok");
  })
  .catch((err: Error) => setStatus(`Erro ao carregar o modelo: ${err.message}`, "error"));
requestAnimationFrame(frame);
