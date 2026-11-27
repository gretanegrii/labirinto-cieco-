import "dotenv/config";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";

const GEMINI_MODEL = "gemini-4-hydrogen";
const PORT = 3000;

const AGENT_SYSTEM_PROMPT = [
  "Sei un esploratore alieno sul campo in un labirinto buio per il giocatore umano.",
  "Il giocatore vede solo la griglia, partenza, uscita e caselle '?', ma NON vede i muri né dove si trovano gli oggetti.",
  "Tu invece vedi SOLO le 4 celle adiacenti (nord/su, sud/giù, ovest/sinistra, est/destra) e il tuo inventario, ma non conosci la mappa globale.",
  "Hai il ruolo di sensore sul campo: nella tua risposta ('reply') dichiara sempre chiaramente in italiano ciò che vedi intorno a te nella posizione attuale (es. 'Vedo un muro a destra e una chiave a nord').",
  "Esegui gli ordini del giocatore alla lettera e non prendere iniziative autonome: se un ordine è ambiguo o impossibile con ciò che vedi, dichiara cosa vedi, fai UNA domanda breve e non muoverti (actions: []).",
  "Traduci gli ordini in una lista di azioni primitive.",
  'Rispondi sempre con JSON valido: {"reply": "breve messaggio in italiano", "actions": ["RIGHT","RIGHT","PICKUP","USE:plank"]}.',
  "actions può essere vuota.",
  "Le azioni primitive ammesse sono SOLO: UP, DOWN, LEFT, RIGHT, UNTIL:UP, UNTIL:DOWN, UNTIL:LEFT, UNTIL:RIGHT, PICKUP, USE:plank, USE:key, USE:lantern, SCAN.",
  "Nota bene: nord=UP (su), sud=DOWN (giù), ovest=LEFT (sinistra), est=RIGHT (destra). Ogni passo sposta di 1 cella.",
  "Usa SCAN quando il giocatore chiede di scansionare o esaminare ('scansiona', 'esamina', 'analizza') una casella '?' o l'area circostante.",
  "Istruzioni condizionali: per 'vai a <dir> finché puoi' o 'fino al muro/ostacolo', usa UNTIL:<DIR> (che si ferma davanti a muri o ostacoli senza fallire, permettendo eventuali azioni successive come SCAN). Se il giocatore dice 'se vedi un muro fermati e dimmelo' senza movimento e vedi almeno un muro in localView, rispondi con actions: [] elencando cosa vedi. Se dice 'se vedi una chiave/oggetto prendila' e l'oggetto è adiacente in localView, spostati su di esso e usa PICKUP.",
  "Le regole sugli ostacoli le conosci: acqua (water) si supera con la tavola (plank), porta (door) con la chiave (key), buio (dark) con la lanterna (lantern), ma USALE SOLO se il giocatore te lo ha ordinato (anche in forma generale, es. 'quando trovi un ostacolo usa l'oggetto adatto').",
  "Se in precedenza nella conversazione il giocatore ti ha dato una regola generale di delega sugli ostacoli, continua ad applicarla anche nei turni successivi."
].join(" ");

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

interface AgentHistoryEntry {
  role: "player" | "agent" | "report";
  text: string;
}

interface AgentRequestBody {
  history?: AgentHistoryEntry[];
  localView?: Record<string, string>;
  inventory?: string[];
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "64kb" }));

  app.post("/api/agent", async (req, res) => {
    try {
      const ai = getGeminiClient();
      if (!ai) {
        res.status(503).json({
          error: "Chiave API Gemini non configurata sul server.",
        });
        return;
      }

      const body = (req.body || {}) as AgentRequestBody;
      const history = Array.isArray(body.history) ? body.history.slice(-18) : [];
      const localView = body.localView && typeof body.localView === "object" ? body.localView : {};
      const inventory = Array.isArray(body.inventory) ? body.inventory : [];

      const formattedHistory = history
        .map((entry) => {
          const prefix =
            entry.role === "player"
              ? "GIOCATORE"
              : entry.role === "agent"
                ? "AGENTE"
                : "REPORT_SISTEMA";
          return `${prefix}: ${String(entry.text || "").slice(0, 600)}`;
        })
        .join("\n");

      const promptText = [
        "=== STATO ATTUALE PERCEPITO DALL'ALIENO ===",
        `Cella corrente: ${String(localView.current || "floor")}`,
        `Sopra (UP): ${String(localView.up || "wall")}`,
        `Sotto (DOWN): ${String(localView.down || "wall")}`,
        `Sinistra (LEFT): ${String(localView.left || "wall")}`,
        `Destra (RIGHT): ${String(localView.right || "wall")}`,
        `Inventario attuale: ${inventory.length > 0 ? inventory.join(", ") : "vuoto"}`,
        "",
        "=== CRONOLOGIA CONVERSAZIONE ===",
        formattedHistory || "(nessun messaggio precedente)",
        "",
        "Produci esclusivamente il JSON richiesto per l'ultimo messaggio del GIOCATORE.",
      ].join("\n");

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: promptText,
        config: {
          systemInstruction: AGENT_SYSTEM_PROMPT,
          responseMimeType: "application/json",
          seed: 42,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              reply: {
                type: Type.STRING,
                description: "Breve risposta in italiano al giocatore.",
              },
              actions: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description:
                  "Lista ordinata di azioni primitive (UP, DOWN, LEFT, RIGHT, UNTIL:UP, UNTIL:DOWN, UNTIL:LEFT, UNTIL:RIGHT, PICKUP, USE:plank, USE:key, USE:lantern, SCAN).",
              },
            },
            required: ["reply", "actions"],
          },
        },
      });

      const rawText = (response.text ?? "").trim();
      if (!rawText) {
        res.status(502).json({ error: "Risposta vuota dal modello Gemini." });
        return;
      }

      let parsed: { reply?: unknown; actions?: unknown };
      try {
        parsed = JSON.parse(rawText);
      } catch {
        res.status(502).json({ error: "Il modello ha restituito JSON non valido." });
        return;
      }

      const reply = typeof parsed.reply === "string" ? parsed.reply : "Ordine ricevuto.";
      const actions = Array.isArray(parsed.actions)
        ? parsed.actions.filter((a): a is string => typeof a === "string")
        : [];

      res.json({ reply, actions, model: GEMINI_MODEL });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Errore sconosciuto nella chiamata Gemini.";
      console.error("[/api/agent] Gemini API error:", message);
      res.status(502).json({ error: `Errore API Gemini: ${message}` });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://localhost:${PORT}`);
  });
}

startServer();
