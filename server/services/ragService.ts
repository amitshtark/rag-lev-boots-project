import dotenv from 'dotenv';
import fs from 'fs/promises';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';
import sequelize from '../config/database';
import KnowledgeBase from '../models/KnowledgeBase';
import { QueryTypes } from 'sequelize';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config({ path: path.resolve(__dirname, '../.env'), override: true });

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY?.trim(),
  httpOptions: { apiVersion: 'v1beta' },
});

const ARTICLE_IDS = [
  'military-deployment-report',
  'urban-commuting',
  'hover-polo',
  'warehousing',
  'consumer-safety',
];

const PDF_FILES = [
  'OpEd - A Revolution at Our Feet.pdf',
  'Research Paper - Gravitational Reversal Physics.pdf',
  'White Paper - The Development of Localized Gravity Reversal Technology.pdf',
];

const SLACK_CHANNELS = ['lab-notes', 'engineering', 'offtopic'];
const SLACK_API_BASE = 'https://lev-boots-slack-api.jona-581.workers.dev';

let cachedAvailableModels: string[] | null = null;

const PREFERRED_MODELS = [
  'gemini-flash-lite-latest',
  'gemini-flash-latest',
  'gemini-3.8-flash',
  'gemma-3-27b-it',
  'gemma-3-12b-it',
];

async function sleep(ms: number) {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function getCandidateModels(): Promise<string[]> {
  if (cachedAvailableModels && cachedAvailableModels.length > 0) {
    return cachedAvailableModels;
  }

  try {
    const discovered: string[] = [];
    const pager = await ai.models.list();
    for await (const m of pager) {
      const name = (m.name || '').replace(/^models\//, '');
      const actions = (m as any).supportedGenerationMethods || (m as any).supportedActions || [];
      if (
        name &&
        (actions.length === 0 || actions.includes('generateContent')) &&
        !name.includes('embedding') &&
        !name.includes('imagen') &&
        !name.includes('veo')
      ) {
        discovered.push(name);
      }
    }

    const ordered = [
      ...PREFERRED_MODELS.filter((m) => discovered.includes(m)),
      ...discovered.filter(
        (m) =>
          !PREFERRED_MODELS.includes(m) &&
          (m.includes('flash') || m.startsWith('gemma-3'))
      ),
    ];

    if (ordered.length > 0) {
      cachedAvailableModels = ordered;
      console.log('Discovered generation models:', ordered);
      return ordered;
    }
  } catch (err) {
    console.warn('Could not dynamically list models, using fallback list:', err);
  }

  return PREFERRED_MODELS;
}

function chunkText(text: string, wordsPerChunk = 400, overlap = 50): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const chunks: string[] = [];
  let i = 0;

  while (i < words.length) {
    const chunk = words.slice(i, i + wordsPerChunk).join(' ');
    chunks.push(chunk);
    i += wordsPerChunk - overlap;
  }

  return chunks;
}

async function getEmbedding(text: string): Promise<number[]> {
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const response = await ai.models.embedContent({
        model: 'gemini-embedding-001',
        contents: text,
        config: {
          outputDimensionality: 768,
        },
      });

      const values = response.embeddings?.[0]?.values;
      if (!values) {
        throw new Error('Failed to generate embedding: no values returned');
      }

      console.log('Generated embedding length:', values.length);
      return values;
    } catch (error: any) {
      const status = error?.status;
      if ((status === 429 || status === 503) && attempt < 4) {
        await sleep(attempt * 1000);
        continue;
      }
      console.error('--- EMBEDDING ERROR ---', error);
      throw error;
    }
  }

  throw new Error('Failed to generate embedding after retries');
}

async function insertChunk(
  source: string,
  sourceId: string,
  chunkIndex: number,
  chunkContent: string
) {
  const embedding = await getEmbedding(chunkContent);
  const vectorString = `[${embedding.join(',')}]`;

  await sequelize.query(
    `INSERT INTO knowledge_base
       (source, source_id, chunk_index, chunk_content, embeddings_768, created_at, updated_at)
     VALUES
       (:source, :source_id, :chunk_index, :chunk_content, :embeddings_768::vector, NOW(), NOW())`,
    {
      replacements: {
        source,
        source_id: sourceId,
        chunk_index: chunkIndex,
        chunk_content: chunkContent,
        embeddings_768: vectorString,
      },
      type: QueryTypes.INSERT,
    }
  );
}

async function loadArticles() {
  for (let i = 0; i < ARTICLE_IDS.length; i++) {
    const id = ARTICLE_IDS[i];
    const sourceId = `article-${i + 1}_${id}`;

    const existing = await KnowledgeBase.findOne({
      where: { source: 'article', source_id: sourceId },
    });
    if (existing) {
      console.log(`Skipping ${sourceId} (already loaded)`);
      continue;
    }

    const url = `https://gist.githubusercontent.com/JonaCodes/394d01021d1be03c9fe98cd9696f5cf3/raw/${sourceId}.md`;
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch ${sourceId}: ${response.statusText}`);
    }

    const text = await response.text();
    const chunks = chunkText(text, 400);
    console.log(`Processing ${sourceId} (${chunks.length} chunks)...`);

    for (let chunkIndex = 0; chunkIndex < chunks.length; chunkIndex++) {
      await insertChunk('article', sourceId, chunkIndex, chunks[chunkIndex]);
    }
  }
}

async function extractPdfText(buffer: Buffer): Promise<string> {
  const mod: any = await import('pdf-parse');
  if (typeof mod === 'function') {
    const parsed = await mod(buffer);
    return parsed.text || '';
  }
  if (typeof mod.default === 'function') {
    const parsed = await mod.default(buffer);
    return parsed.text || '';
  }
  if (typeof mod.PDFParse === 'function') {
    const parser = new mod.PDFParse({ data: buffer });
    const parsed = await parser.getText();
    return parsed.text || '';
  }
  throw new Error('Unsupported pdf-parse export format');
}

async function loadPdfs() {
  const pdfDir = path.resolve(__dirname, '../knowledge_pdfs');

  for (const fileName of PDF_FILES) {
    const sourceId = fileName;

    const existing = await KnowledgeBase.findOne({
      where: { source: 'pdf', source_id: sourceId },
    });
    if (existing) {
      console.log(`Skipping PDF ${sourceId} (already loaded)`);
      continue;
    }

    const filePath = path.join(pdfDir, fileName);
    const buffer = await fs.readFile(filePath);
    const text = await extractPdfText(buffer);
    const chunks = chunkText(text, 400);
    console.log(`Processing PDF ${sourceId} (${chunks.length} chunks)...`);

    for (let chunkIndex = 0; chunkIndex < chunks.length; chunkIndex++) {
      await insertChunk('pdf', sourceId, chunkIndex, chunks[chunkIndex]);
    }
  }
}

async function fetchSlackPage(channel: string, page: number): Promise<any> {
  const url = `${SLACK_API_BASE}/?channel=${encodeURIComponent(channel)}&page=${page}`;

  for (let attempt = 1; attempt <= 5; attempt++) {
    const res = await fetch(url);
    if (res.status === 429 || res.status === 503) {
      const retryAfter = Number(res.headers.get('retry-after')) || attempt * 1.5;
      console.warn(`Slack API rate-limited (${res.status}) on ${channel} page ${page}, waiting ${retryAfter}s...`);
      await sleep(retryAfter * 1000);
      continue;
    }
    if (!res.ok) {
      throw new Error(`Failed to fetch Slack channel ${channel} page ${page}: ${res.statusText}`);
    }
    return res.json();
  }

  throw new Error(`Exceeded retries fetching Slack channel ${channel} page ${page}`);
}

function formatSlackMessages(payload: any): { messages: string[]; hasMore: boolean } {
  const rawList = Array.isArray(payload)
    ? payload
    : payload?.messages || payload?.data || payload?.items || [];

  const formatted = rawList
    .map((msg: any) => {
      if (typeof msg === 'string') return msg;
      const user = msg.user || msg.username || msg.author || 'unknown';
      const ts = msg.ts || msg.timestamp || '';
      const text = msg.text || msg.message || msg.content || '';
      return text ? `[${user}${ts ? ` @ ${ts}` : ''}]: ${text}` : '';
    })
    .filter(Boolean);

  const hasMore =
    typeof payload?.has_more === 'boolean'
      ? payload.has_more
      : typeof payload?.hasMore === 'boolean'
        ? payload.hasMore
        : rawList.length > 0;

  return { messages: formatted, hasMore };
}

async function loadSlackChannels() {
  for (const channel of SLACK_CHANNELS) {
    const sourceId = `slack-${channel}`;

    const existing = await KnowledgeBase.findOne({
      where: { source: 'slack', source_id: sourceId },
    });
    if (existing) {
      console.log(`Skipping Slack ${sourceId} (already loaded)`);
      continue;
    }

    const allMessages: string[] = [];
    let page = 1;

    while (true) {
      const payload = await fetchSlackPage(channel, page);
      const { messages, hasMore } = formatSlackMessages(payload);
      allMessages.push(...messages);

      if (!hasMore || messages.length === 0) {
        break;
      }

      page += 1;
      await sleep(400);
    }

    const combinedText = allMessages.join('\n');
    const chunks = chunkText(combinedText, 400);
    console.log(`Processing Slack ${sourceId} (${allMessages.length} messages, ${chunks.length} chunks)...`);

    for (let chunkIndex = 0; chunkIndex < chunks.length; chunkIndex++) {
      await insertChunk('slack', sourceId, chunkIndex, chunks[chunkIndex]);
    }
  }
}

export const loadAllData = async () => {
  try {
    console.log('Starting data load...');
    await loadArticles();
    await loadPdfs();
    await loadSlackChannels();
    console.log('Data load completed!');
  } catch (error) {
    console.error('--- LOAD ALL DATA ERROR ---', error);
    throw error;
  }
};

export const ask = async (userQuestion: string): Promise<string> => {
  try {
    const questionEmbedding = await getEmbedding(userQuestion);
    const vectorString = `[${questionEmbedding.join(',')}]`;

    const results = await sequelize.query<{ chunk_content: string }>(
      `SELECT chunk_content
       FROM knowledge_base
       WHERE embeddings_768 IS NOT NULL
       ORDER BY embeddings_768 <=> :embedding::vector
       LIMIT 5`,
      {
        replacements: { embedding: vectorString },
        type: QueryTypes.SELECT,
      }
    );

    const context = results
      .map((r: { chunk_content: string }) => r.chunk_content)
      .join('\n\n---\n\n');

    const prompt = `You are a helpful assistant answering questions about Lev-Boots.
Answer the user's question based ONLY on the provided context below.
If the answer cannot be found in the context, state clearly that you do not have enough information to answer.

Context:
${context}

User Question: ${userQuestion}`;

    const models = await getCandidateModels();
    let lastError: unknown;

    for (let round = 0; round < 3; round++) {
      if (round > 0) {
        await sleep(round * 1000);
      }

      for (const model of models) {
        try {
          const response = await ai.models.generateContent({
            model,
            contents: prompt,
          });
          if (response.text) {
            console.log(`Answered by model: ${model}`);
            return response.text;
          }
        } catch (err: any) {
          lastError = err;
          const status = err?.status;
          console.warn(`Model ${model} failed with status ${status}, trying next...`);
          if (status === 404 || status === 503 || status === 429) {
            continue;
          }
          throw err;
        }
      }
    }

    throw lastError || new Error('No available model returned a response.');
  } catch (error) {
    console.error('--- ASK ERROR ---', error);
    throw error;
  }
};