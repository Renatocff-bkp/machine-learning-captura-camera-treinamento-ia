// Servidor local. O Bun empacota o index.html e o TypeScript importado por ele
// sob demanda; /models/shape-mlp.json entrega o modelo treinado.
//
//   bun start             → http://localhost:3000
//   PORT=8080 bun start   → outra porta
//
// A câmera (getUserMedia) só funciona em "contexto seguro": https ou
// localhost. Por isso o endereço é localhost, e não o IP da máquina.

import index from "./index.html";

const MODEL_PATH = "models/shape-mlp.json";

const server = Bun.serve({
  port: Number(process.env.PORT ?? 3000),
  development: process.env.NODE_ENV !== "production",
  routes: {
    "/": index,
    "/models/shape-mlp.json": async () => {
      const file = Bun.file(MODEL_PATH);
      return (await file.exists())
        ? new Response(file, { headers: { "Cache-Control": "no-cache" } })
        : new Response("Modelo não encontrado. Rode: bun run train", { status: 404 });
    },
  },
});

console.log(`Hand Drawing Shape Guesser rodando em ${server.url}`);
