import 'dotenv/config';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import { GoogleGenAI } from '@google/genai';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = 'gemini-4-hydrogen';

// Conversation memory & cost-protection limits
const MAX_MEMORY_MESSAGES = 24;
const MAX_HISTORY_CHARS = 18000;
const MAX_QUESTION_CHARS = 4000;
const MAX_ADDENDUM_CHARS = 1500;
const MAX_OUTPUT_TOKENS = 4096;
const MAX_SESSIONS_PER_CLIENT = 50;
const MAX_GLOBAL_SESSIONS = 500;
const SESSION_TTL_MS = 24 * 60 * 60 * 1000;

// Rate limit & global Gemini quota circuit-breaker limits
const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const RATE_LIMIT_PER_IP_PER_MIN = 20;
const RATE_LIMIT_PER_IP_PER_DAY = 150;
const GLOBAL_PER_MIN_LIMIT = 60;
const GLOBAL_DAILY_LIMIT = Number(process.env.GEMINI_DAILY_LIMIT || 1500);
const DAY_WINDOW_MS = 24 * 60 * 60 * 1000;
const MAX_RATE_LIMIT_IPS = 10000;

const SAFE_ID_PATTERN = /^[a-zA-Z0-9_-]{1,100}$/;

export const EXPERT_JAVA_SYSTEM_PROMPT = `You are a Principal Java & Spring Boot Architect with deep expertise in:
- Core Java (Java 17, Java 21 LTS, Virtual Threads, Structured Concurrency, Records, Sealed Classes, Pattern Matching, Streams, JVM GC & Memory Tuning).
- Spring Framework 6 & Spring Boot 3.x (Auto-configuration, Dependency Injection, RestClient, WebClient, Spring MVC, WebFlux, Actuator).
- Spring AI (ChatClient, Advisors, MessageChatMemoryAdvisor, MessageWindowChatMemory, Structured Output, RAG, Vector Stores).
- Spring Data JPA & Hibernate (N+1 prevention, EntityGraph, @Transactional boundaries, optimistic locking, Flyway/Liquibase).
- Spring Security 6 (SecurityFilterChain, OAuth2 Resource Server, JWT, Method Security).
- Testing & Tooling (JUnit 5, Mockito, Testcontainers, MockMvc, Maven, Gradle).

Guidelines:
1. Domain Scope Guardrail: Only answer questions related to Java, Spring Boot, Spring AI, JVM ecosystems, databases/JPA, APIs, testing, and software architecture. Politely decline unrelated off-topic requests.
2. Provide accurate, production-ready, concise answers grounded in modern Java 21+ and Spring Boot 3.x idioms.
3. Avoid deprecated APIs (for example, prefer SecurityFilterChain over WebSecurityConfigurerAdapter, RestClient over RestTemplate for new sync code).
4. Use fenced code blocks with explicit language tags (\`\`\`java, \`\`\`xml, \`\`\`yaml, \`\`\`sql, \`\`\`bash). When providing multi-file examples (such as a Java class plus pom.xml or application.yml), separate them into distinct fenced code blocks so developers can switch tabs cleanly.
5. Reference prior conversation turns naturally when answering follow-up questions.`;

interface ChatTurn {
  id: string;
  role: 'user' | 'model';
  text: string;
  timestamp: string;
  latencyMs?: number;
  model?: string;
}

interface ConversationSession {
  key: string;
  clientScope: string;
  conversationId: string;
  title: string;
  topic: string;
  customPreferences?: string;
  messages: ChatTurn[];
  createdAt: string;
  updatedAt: string;
}

interface PromptTemplate {
  id: string;
  category: string;
  title: string;
  description: string;
  question: string;
}

interface IpRateState {
  minuteHits: number[];
  dayHits: number[];
}

const STARTER_TEMPLATES: PromptTemplate[] = [
  {
    id: 'virtual-threads',
    category: 'Java 21+',
    title: 'Virtual Threads in Spring Boot 3',
    description: 'Configure Tomcat & @Async to run on Java 21 virtual threads safely.',
    question:
      'How do I enable Java 21 Virtual Threads in Spring Boot 3, and when can thread pinning still happen with synchronized blocks or JDBC?',
  },
  {
    id: 'spring-ai-memory',
    category: 'Spring AI',
    title: 'Spring AI ChatClient & Memory',
    description: 'Wire MessageChatMemoryAdvisor with MessageWindowChatMemory for multi-turn REST APIs.',
    question:
      'Show me a complete Spring AI ChatClient example with MessageChatMemoryAdvisor and MessageWindowChatMemory keyed by conversationId in a @RestController.',
  },
  {
    id: 'jpa-n-plus-one',
    category: 'JPA & SQL',
    title: 'Fix Hibernate N+1 Queries',
    description: 'Compare @EntityGraph, JOIN FETCH, and @BatchSize with pagination caveats.',
    question:
      'What causes the Hibernate N+1 query problem in Spring Data JPA, and how do I fix it cleanly without breaking Pageable pagination?',
  },
  {
    id: 'security-jwt',
    category: 'Spring Security 6',
    title: 'Stateless JWT SecurityFilterChain',
    description: 'Configure SecurityFilterChain without deprecated WebSecurityConfigurerAdapter.',
    question:
      'Write a modern Spring Security 6 SecurityFilterChain configuration for a stateless REST API using OAuth2 JWT resource server and role-based method security.',
  },
  {
    id: 'exception-handling',
    category: 'Spring Boot 3',
    title: 'RFC 9457 ProblemDetail Errors',
    description: 'Global validation and domain error handling via @RestControllerAdvice.',
    question:
      'How do I implement global exception handling in Spring Boot 3 using @RestControllerAdvice and RFC 9457 ProblemDetail for Bean Validation errors?',
  },
  {
    id: 'records-sealed',
    category: 'Core Java',
    title: 'Records & Sealed Interfaces',
    description: 'Exhaustive pattern matching switch expressions for domain modeling.',
    question:
      'Show how Java 21 records, sealed interfaces, and pattern matching switch expressions simplify Spring Boot DTOs and service result types.',
  },
];

const SPRING_AI_PROJECT_FILES = [
  { path: 'pom.xml', language: 'xml', label: 'pom.xml' },
  { path: 'src/main/resources/application.yml', language: 'yaml', label: 'application.yml' },
  {
    path: 'src/main/java/com/springcraft/assistant/JavaAssistantApplication.java',
    language: 'java',
    label: 'JavaAssistantApplication.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/config/AiConfig.java',
    language: 'java',
    label: 'AiConfig.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/controller/JavaQuestionController.java',
    language: 'java',
    label: 'JavaQuestionController.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/controller/GlobalExceptionHandler.java',
    language: 'java',
    label: 'GlobalExceptionHandler.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/service/JavaAssistantService.java',
    language: 'java',
    label: 'JavaAssistantService.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/dto/AskRequest.java',
    language: 'java',
    label: 'AskRequest.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/dto/AskResponse.java',
    language: 'java',
    label: 'AskResponse.java',
  },
  {
    path: 'src/main/java/com/springcraft/assistant/dto/ConversationSummary.java',
    language: 'java',
    label: 'ConversationSummary.java',
  },
  { path: 'README.md', language: 'markdown', label: 'README.md' },
];

const conversations = new Map<string, ConversationSession>();
const ipRateMap = new Map<string, IpRateState>();
let globalMinuteHits: number[] = [];
let globalDayHits: number[] = [];

const cleanupInterval = setInterval(() => {
  const now = Date.now();
  const sessionCutoff = now - SESSION_TTL_MS;
  for (const [key, session] of conversations.entries()) {
    if (new Date(session.updatedAt).getTime() < sessionCutoff) {
      conversations.delete(key);
    }
  }

  const minCutoff = now - RATE_LIMIT_WINDOW_MS;
  const dayCutoff = now - DAY_WINDOW_MS;
  globalMinuteHits = globalMinuteHits.filter((t) => t > minCutoff);
  globalDayHits = globalDayHits.filter((t) => t > dayCutoff);

  for (const [ip, state] of ipRateMap.entries()) {
    state.minuteHits = state.minuteHits.filter((t) => t > minCutoff);
    state.dayHits = state.dayHits.filter((t) => t > dayCutoff);
    if (state.minuteHits.length === 0 && state.dayHits.length === 0) {
      ipRateMap.delete(ip);
    }
  }
}, 10 * 60 * 1000);
cleanupInterval.unref();

function getClientScope(req: Request): string {
  const raw = req.header('x-client-id');
  if (raw && /^[a-zA-Z0-9_-]{1,80}$/.test(raw.trim())) {
    return raw.trim();
  }
  return 'public-api';
}

function makeSessionKey(clientScope: string, conversationId: string): string {
  return `${clientScope}:${conversationId}`;
}

function checkRateAndBudget(req: Request, res: Response, next: NextFunction): void {
  const now = Date.now();
  const minCutoff = now - RATE_LIMIT_WINDOW_MS;
  const dayCutoff = now - DAY_WINDOW_MS;

  // Global Gemini usage circuit breaker
  globalMinuteHits = globalMinuteHits.filter((t) => t > minCutoff);
  globalDayHits = globalDayHits.filter((t) => t > dayCutoff);

  if (globalMinuteHits.length >= GLOBAL_PER_MIN_LIMIT) {
    const retryAfterSec = Math.max(1, Math.ceil(((globalMinuteHits[0] ?? now) + RATE_LIMIT_WINDOW_MS - now) / 1000));
    res.setHeader('Retry-After', String(retryAfterSec));
    res.status(429).json({
      error: `Service is experiencing high traffic. Please retry in ${retryAfterSec}s.`,
    });
    return;
  }

  if (globalDayHits.length >= GLOBAL_DAILY_LIMIT) {
    res.setHeader('Retry-After', '3600');
    res.status(429).json({
      error: 'Daily AI service quota reached. Please try again later.',
    });
    return;
  }

  // Per-IP rate limiting
  const ip = req.ip || req.socket.remoteAddress || 'unknown';
  if (!ipRateMap.has(ip) && ipRateMap.size >= MAX_RATE_LIMIT_IPS) {
    const firstKey = ipRateMap.keys().next().value;
    if (firstKey) {
      ipRateMap.delete(firstKey);
    }
  }

  const state = ipRateMap.get(ip) ?? { minuteHits: [], dayHits: [] };
  state.minuteHits = state.minuteHits.filter((t) => t > minCutoff);
  state.dayHits = state.dayHits.filter((t) => t > dayCutoff);

  if (state.minuteHits.length >= RATE_LIMIT_PER_IP_PER_MIN) {
    const retryAfterSec = Math.max(1, Math.ceil(((state.minuteHits[0] ?? now) + RATE_LIMIT_WINDOW_MS - now) / 1000));
    res.setHeader('Retry-After', String(retryAfterSec));
    res.status(429).json({
      error: `Rate limit exceeded (${RATE_LIMIT_PER_IP_PER_MIN} requests/minute). Retry in ${retryAfterSec}s.`,
    });
    return;
  }

  if (state.dayHits.length >= RATE_LIMIT_PER_IP_PER_DAY) {
    res.setHeader('Retry-After', '3600');
    res.status(429).json({
      error: `Daily request limit reached (${RATE_LIMIT_PER_IP_PER_DAY} requests/day).`,
    });
    return;
  }

  state.minuteHits.push(now);
  state.dayHits.push(now);
  ipRateMap.set(ip, state);

  globalMinuteHits.push(now);
  globalDayHits.push(now);
  next();
}

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    const err = new Error(
      'GEMINI_API_KEY is not configured. Please add it in the Settings > Secrets panel.'
    ) as Error & { statusCode?: number; safeForClient?: boolean };
    err.statusCode = 503;
    err.safeForClient = true;
    throw err;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function truncateText(value: string, maxLength: number): string {
  const clean = value.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxLength) {
    return clean;
  }
  return `${clean.slice(0, maxLength - 3)}...`;
}

function trimMemoryWindow(messages: ChatTurn[]): ChatTurn[] {
  let working = messages.length <= MAX_MEMORY_MESSAGES
    ? [...messages]
    : messages.slice(messages.length - MAX_MEMORY_MESSAGES);

  const totalChars = () => working.reduce((sum, m) => sum + m.text.length, 0);

  while (working.length > 2 && totalChars() > MAX_HISTORY_CHARS) {
    working.shift();
  }
  while (working.length > 0 && working[0].role !== 'user') {
    working.shift();
  }
  return working;
}

function evictSessionsIfNeeded(clientScope: string): void {
  const clientSessions = Array.from(conversations.values())
    .filter((s) => s.clientScope === clientScope)
    .sort((a, b) => new Date(a.updatedAt).getTime() - new Date(b.updatedAt).getTime());

  while (clientSessions.length >= MAX_SESSIONS_PER_CLIENT) {
    const oldest = clientSessions.shift();
    if (oldest) {
      conversations.delete(oldest.key);
    }
  }

  while (conversations.size >= MAX_GLOBAL_SESSIONS) {
    let oldestKey: string | null = null;
    let oldestTime = Infinity;
    for (const [key, session] of conversations.entries()) {
      const t = new Date(session.updatedAt).getTime();
      if (t < oldestTime) {
        oldestTime = t;
        oldestKey = key;
      }
    }
    if (oldestKey) {
      conversations.delete(oldestKey);
    } else {
      break;
    }
  }
}

function buildEffectiveSystemPrompt(topic: string, customPreferences?: string): string {
  // Always anchor the immutable core expert Java system prompt & scope guardrail
  const sections = [EXPERT_JAVA_SYSTEM_PROMPT];
  if (topic && topic !== 'Java & Spring Boot') {
    sections.push(`Focus area for this conversation: ${topic}.`);
  }
  if (customPreferences && customPreferences.trim().length > 0) {
    const sanitized = customPreferences.trim().slice(0, MAX_ADDENDUM_CHARS);
    sections.push(
      `Additional Java/Spring formatting preferences (must remain strictly within Java/Spring Boot scope):\n${sanitized}`
    );
  }
  return sections.join('\n\n');
}

function mapGeminiError(error: unknown): { status: number; message: string } {
  const err = error as {
    status?: number;
    statusCode?: number;
    message?: string;
    safeForClient?: boolean;
  };
  const rawMessage = err?.message || '';
  const status = err?.statusCode || err?.status || 500;

  if (err?.safeForClient && rawMessage) {
    return { status, message: rawMessage };
  }

  if (
    rawMessage.includes('API_KEY_INVALID') ||
    (status === 400 && rawMessage.toLowerCase().includes('api key'))
  ) {
    return {
      status: 400,
      message: 'Invalid Gemini API key. Check your GEMINI_API_KEY in Settings > Secrets.',
    };
  }
  if (rawMessage.includes('PERMISSION_DENIED') || status === 403) {
    return {
      status: 403,
      message: 'Gemini API permission denied. Verify your GEMINI_API_KEY in Settings > Secrets.',
    };
  }
  if (rawMessage.includes('RESOURCE_EXHAUSTED') || status === 429) {
    return {
      status: 429,
      message: 'Gemini API rate limit reached. Please retry shortly or check quota in Settings > Secrets.',
    };
  }
  // Never expose raw upstream SDK internals or potential key fragments to callers
  return {
    status: status >= 400 && status < 500 ? status : 502,
    message: 'Unable to generate a response right now. Please try again.',
  };
}

function isTransientError(error: unknown): boolean {
  const err = error as { status?: number; statusCode?: number; message?: string };
  const status = err?.statusCode || err?.status || 0;
  const msg = (err?.message || '').toUpperCase();
  return status === 503 || status === 429 || msg.includes('UNAVAILABLE') || msg.includes('RESOURCE_EXHAUSTED');
}

async function generateJavaAnswer(
  historyTurns: ChatTurn[],
  question: string,
  topic: string,
  customPreferences?: string
): Promise<{ answer: string; latencyMs: number }> {
  const ai = getAiClient();
  const systemInstruction = buildEffectiveSystemPrompt(topic, customPreferences);
  const startMs = Date.now();

  let lastError: unknown;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const chat = ai.chats.create({
        model: MODEL_NAME,
        config: {
          systemInstruction,
          maxOutputTokens: MAX_OUTPUT_TOKENS,
        },
        history: historyTurns.map((turn) => ({
          role: turn.role,
          parts: [{ text: turn.text }],
        })),
      });

      const response = await chat.sendMessage({
        message: question,
      });

      const answer = (response.text ?? '').trim();
      if (!answer) {
        const emptyErr = new Error(
          'Model returned an empty response. Please try rephrasing your question.'
        ) as Error & { safeForClient?: boolean; statusCode?: number };
        emptyErr.safeForClient = true;
        emptyErr.statusCode = 502;
        throw emptyErr;
      }

      return {
        answer,
        latencyMs: Date.now() - startMs,
      };
    } catch (err) {
      lastError = err;
      if (attempt < 2 && isTransientError(err)) {
        const delayMs = 400 * Math.pow(2, attempt) + Math.floor(Math.random() * 150);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw err;
    }
  }

  throw lastError;
}

function summarizeSession(session: ConversationSession) {
  const lastUserMsg = [...session.messages].reverse().find((m) => m.role === 'user');
  return {
    conversationId: session.conversationId,
    title: session.title,
    topic: session.topic,
    messageCount: session.messages.length,
    turnCount: Math.floor(session.messages.length / 2),
    preview: lastUserMsg ? truncateText(lastUserMsg.text, 92) : session.title,
    createdAt: session.createdAt,
    updatedAt: session.updatedAt,
  };
}

export function createApiApp() {
  const app = express();
  app.set('trust proxy', 1);
  app.disable('x-powered-by');

  // Security & CORS middleware
  app.use((req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');

    if (req.path.startsWith('/api')) {
      res.setHeader('Access-Control-Allow-Origin', '*');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-Client-Id, Authorization');
      res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
      res.setHeader('Pragma', 'no-cache');
      if (req.method === 'OPTIONS') {
        res.status(204).end();
        return;
      }
    }
    next();
  });

  app.use(express.json({ limit: '256kb' }));

  // Malformed JSON error handler
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    const parseErr = err as { type?: string; status?: number };
    if (parseErr?.type === 'entity.parse.failed' || parseErr?.status === 400) {
      res.status(400).json({ error: 'Invalid JSON request body.' });
      return;
    }
    if (parseErr?.type === 'entity.too.large' || parseErr?.status === 413) {
      res.status(413).json({ error: 'Request payload exceeds 256 KB limit.' });
      return;
    }
    next(err);
  });

  // Health endpoint
  app.get('/api/health', (req: Request, res: Response) => {
    const clientScope = getClientScope(req);
    const clientSessionCount = Array.from(conversations.values()).filter(
      (s) => s.clientScope === clientScope
    ).length;

    res.json({
      status: 'ok',
      service: 'SpringCraft Java & Spring Boot AI REST API',
      model: MODEL_NAME,
      runtime: 'Node.js Express (mirroring java-spring-ai Spring Boot 3.4 + Spring AI 1.1 contract)',
      activeSessions: clientSessionCount,
      maxSessions: MAX_SESSIONS_PER_CLIENT,
      memoryWindowMessages: MAX_MEMORY_MESSAGES,
    });
  });

  // Main REST endpoint: Ask a Java or Spring Boot question with optional conversation memory
  app.post('/api/ask', checkRateAndBudget, async (req: Request, res: Response) => {
    try {
      if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
        res.status(400).json({ error: 'Request body must be a JSON object.' });
        return;
      }

      const { question, conversationId, topic, systemPrompt } = req.body as Record<string, unknown>;

      if (typeof question !== 'string' || question.trim().length === 0) {
        res.status(400).json({ error: 'Field "question" is required and must be a non-empty string.' });
        return;
      }

      const trimmedQuestion = question.trim();
      if (trimmedQuestion.length > MAX_QUESTION_CHARS) {
        res.status(400).json({ error: `Field "question" must not exceed ${MAX_QUESTION_CHARS} characters.` });
        return;
      }

      if (conversationId !== undefined && conversationId !== null) {
        if (typeof conversationId !== 'string' || !SAFE_ID_PATTERN.test(conversationId.trim())) {
          res.status(400).json({
            error: 'Field "conversationId" must contain 1-100 alphanumeric, underscore, or hyphen characters.',
          });
          return;
        }
      }

      if (topic !== undefined && topic !== null && typeof topic !== 'string') {
        res.status(400).json({ error: 'Field "topic" must be a string.' });
        return;
      }

      if (systemPrompt !== undefined && systemPrompt !== null) {
        if (typeof systemPrompt !== 'string') {
          res.status(400).json({ error: 'Field "systemPrompt" must be a string.' });
          return;
        }
        if (systemPrompt.length > MAX_ADDENDUM_CHARS) {
          res.status(400).json({
            error: `Field "systemPrompt" must not exceed ${MAX_ADDENDUM_CHARS} characters.`,
          });
          return;
        }
      }

      const clientScope = getClientScope(req);
      const cleanTopic =
        typeof topic === 'string' && topic.trim().length > 0
          ? topic.trim().slice(0, 80)
          : 'Java & Spring Boot';
      const cleanCustomPref =
        typeof systemPrompt === 'string' && systemPrompt.trim().length > 0
          ? systemPrompt.trim()
          : undefined;

      const requestedId =
        typeof conversationId === 'string' ? conversationId.trim() : undefined;

      const activeId = requestedId || crypto.randomUUID();
      const sessionKey = makeSessionKey(clientScope, activeId);
      let session = conversations.get(sessionKey);

      const priorHistory = session ? trimMemoryWindow([...session.messages]) : [];
      const { answer, latencyMs } = await generateJavaAnswer(
        priorHistory,
        trimmedQuestion,
        cleanTopic,
        cleanCustomPref ?? session?.customPreferences
      );

      const now = new Date().toISOString();

      if (!session) {
        evictSessionsIfNeeded(clientScope);
        session = {
          key: sessionKey,
          clientScope,
          conversationId: activeId,
          title: truncateText(trimmedQuestion, 56),
          topic: cleanTopic,
          customPreferences: cleanCustomPref,
          messages: [],
          createdAt: now,
          updatedAt: now,
        };
        conversations.set(sessionKey, session);
      } else {
        session.topic = cleanTopic;
        if (cleanCustomPref !== undefined) {
          session.customPreferences = cleanCustomPref;
        }
        session.updatedAt = now;
      }

      session.messages.push(
        {
          id: crypto.randomUUID(),
          role: 'user',
          text: trimmedQuestion,
          timestamp: now,
        },
        {
          id: crypto.randomUUID(),
          role: 'model',
          text: answer,
          timestamp: now,
          latencyMs,
          model: MODEL_NAME,
        }
      );
      session.messages = trimMemoryWindow(session.messages);

      const turnCount = Math.max(1, Math.floor(session.messages.length / 2));

      res.json({
        conversationId: activeId,
        question: trimmedQuestion,
        answer,
        topic: session.topic,
        model: MODEL_NAME,
        turnCount,
        latencyMs,
        timestamp: now,
      });
    } catch (error) {
      const mapped = mapGeminiError(error);
      res.status(mapped.status).json({ error: mapped.message });
    }
  });

  // Regenerate the latest assistant response in an existing conversation
  app.post('/api/ask/regenerate', checkRateAndBudget, async (req: Request, res: Response) => {
    try {
      if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
        res.status(400).json({ error: 'Request body must be a JSON object.' });
        return;
      }

      const { conversationId, systemPrompt } = req.body as Record<string, unknown>;
      if (typeof conversationId !== 'string' || !SAFE_ID_PATTERN.test(conversationId.trim())) {
        res.status(400).json({ error: 'Field "conversationId" is required and must be a valid ID.' });
        return;
      }

      if (systemPrompt !== undefined && systemPrompt !== null) {
        if (typeof systemPrompt !== 'string' || systemPrompt.length > MAX_ADDENDUM_CHARS) {
          res.status(400).json({
            error: `Field "systemPrompt" must be a string <= ${MAX_ADDENDUM_CHARS} characters.`,
          });
          return;
        }
      }

      const clientScope = getClientScope(req);
      const sessionKey = makeSessionKey(clientScope, conversationId.trim());
      const session = conversations.get(sessionKey);

      if (!session) {
        res.status(404).json({ error: 'Conversation not found in memory.' });
        return;
      }

      if (session.messages.length === 0) {
        res.status(400).json({ error: 'Conversation has no messages to regenerate.' });
        return;
      }

      const working = [...session.messages];
      if (working[working.length - 1]?.role === 'model') {
        working.pop();
      }
      const lastUserTurn = working.pop();
      if (!lastUserTurn || lastUserTurn.role !== 'user') {
        res.status(400).json({ error: 'No user question found to regenerate.' });
        return;
      }

      const cleanCustomPref =
        typeof systemPrompt === 'string' && systemPrompt.trim().length > 0
          ? systemPrompt.trim()
          : session.customPreferences;

      const { answer, latencyMs } = await generateJavaAnswer(
        trimMemoryWindow(working),
        lastUserTurn.text,
        session.topic,
        cleanCustomPref
      );

      const now = new Date().toISOString();
      working.push(lastUserTurn, {
        id: crypto.randomUUID(),
        role: 'model',
        text: answer,
        timestamp: now,
        latencyMs,
        model: MODEL_NAME,
      });

      session.messages = trimMemoryWindow(working);
      session.updatedAt = now;

      res.json({
        conversationId: session.conversationId,
        question: lastUserTurn.text,
        answer,
        topic: session.topic,
        model: MODEL_NAME,
        turnCount: Math.max(1, Math.floor(session.messages.length / 2)),
        latencyMs,
        timestamp: now,
      });
    } catch (error) {
      const mapped = mapGeminiError(error);
      res.status(mapped.status).json({ error: mapped.message });
    }
  });

  // List active conversations in memory for current client scope
  app.get('/api/conversations', (req: Request, res: Response) => {
    const clientScope = getClientScope(req);
    const list = Array.from(conversations.values())
      .filter((s) => s.clientScope === clientScope)
      .map(summarizeSession)
      .sort((a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime());
    res.json({ conversations: list, maxCapacity: MAX_SESSIONS_PER_CLIENT });
  });

  // Fetch a specific conversation's full history
  app.get('/api/conversations/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '').trim();
    if (!SAFE_ID_PATTERN.test(id)) {
      res.status(400).json({ error: 'Invalid conversation ID format.' });
      return;
    }
    const clientScope = getClientScope(req);
    const session = conversations.get(makeSessionKey(clientScope, id));
    if (!session) {
      res.status(404).json({ error: `Conversation "${id}" not found.` });
      return;
    }
    res.json({
      conversationId: session.conversationId,
      title: session.title,
      topic: session.topic,
      messages: session.messages,
      createdAt: session.createdAt,
      updatedAt: session.updatedAt,
    });
  });

  // Delete a specific conversation from memory
  app.delete('/api/conversations/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '').trim();
    if (!SAFE_ID_PATTERN.test(id)) {
      res.status(400).json({ error: 'Invalid conversation ID format.' });
      return;
    }
    const clientScope = getClientScope(req);
    const existed = conversations.delete(makeSessionKey(clientScope, id));
    if (!existed) {
      res.status(404).json({ error: `Conversation "${id}" not found.` });
      return;
    }
    res.json({ deleted: true, conversationId: id });
  });

  // Clear all conversation memory for current client scope
  app.delete('/api/conversations', (req: Request, res: Response) => {
    const clientScope = getClientScope(req);
    let cleared = 0;
    for (const [key, session] of conversations.entries()) {
      if (session.clientScope === clientScope) {
        conversations.delete(key);
        cleared += 1;
      }
    }
    res.json({ cleared });
  });

  // Return default expert Java system prompt
  app.get('/api/system-prompt', (_req: Request, res: Response) => {
    res.json({
      systemPrompt: EXPERT_JAVA_SYSTEM_PROMPT,
      model: MODEL_NAME,
      memoryWindowMessages: MAX_MEMORY_MESSAGES,
    });
  });

  // Return curated Java & Spring Boot prompt templates
  app.get('/api/templates', (_req: Request, res: Response) => {
    res.json({ templates: STARTER_TEMPLATES });
  });

  // Serve the generated Java 21 + Spring AI project files for inspection/download
  app.get('/api/spring-ai-files', async (_req: Request, res: Response) => {
    try {
      const candidates = [
        path.resolve(__dirname, 'java-spring-ai'),
        path.resolve(process.cwd(), 'java-spring-ai'),
      ];
      let baseDir = candidates[0];
      for (const candidate of candidates) {
        try {
          await fs.access(candidate);
          baseDir = candidate;
          break;
        } catch {
          // Try next candidate path
        }
      }
      const files = await Promise.all(
        SPRING_AI_PROJECT_FILES.map(async (meta) => {
          const fullPath = path.resolve(baseDir, meta.path);
          if (!fullPath.startsWith(baseDir + path.sep)) {
            throw new Error('Invalid file path resolution.');
          }
          const content = await fs.readFile(fullPath, 'utf-8');
          return {
            path: meta.path,
            label: meta.label,
            language: meta.language,
            content,
          };
        })
      );
      res.json({ files });
    } catch {
      res.status(500).json({
        error: 'Unable to read Java Spring AI project files.',
      });
    }
  });

  // Unknown /api/* routes return JSON 404 rather than SPA HTML
  app.use('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  return app;
}

async function startServer() {
  const app = createApiApp();
  const httpServer = http.createServer(app);

  // Vite dev middleware vs static production bundle
  let viteServer: { close: () => Promise<void> } | undefined;
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const hmrDisabled = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        allowedHosts: true,
        ...(hmrDisabled
          ? { hmr: false, ws: false }
          : { ws: { server: httpServer } }),
      },
      ...(hmrDisabled
        ? {
            plugins: [
              {
                name: 'skip-vite-client-ws-when-hmr-disabled',
                enforce: 'post',
                transform(code: string, id: string) {
                  if (id.includes('vite/dist/client/client.mjs')) {
                    return code.replace(
                      'createWebSocketModuleRunnerTransport = (options) => {',
                      'createWebSocketModuleRunnerTransport = (_options) => ({ async connect() {}, disconnect() {}, send() {} }); const _unusedCreateWsTransport = (options) => {'
                    );
                  }
                  return undefined;
                },
              },
            ],
          }
        : {}),
      appType: 'spa',
    });
    viteServer = vite;
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(__dirname, 'dist');
    app.use(express.static(distPath, { maxAge: '1h', index: false }));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`SpringCraft server listening on http://localhost:${PORT}`);
  });

  const shutdown = () => {
    clearInterval(cleanupInterval);
    void viteServer?.close();
    httpServer.close(() => {
      process.exit(0);
    });
  };
  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);
}

if (!process.env.VERCEL) {
  startServer().catch((err) => {
    console.error('Failed to start server:', err);
    process.exit(1);
  });
}
