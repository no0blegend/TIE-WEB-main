import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import { Chess } from 'chess.js';
import express from 'express';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.set('trust proxy', true);
app.use(express.json());

const GAMES = new Map();
const ROOM_CLIENTS = new Map();
const PUBLIC_CHAT_CLIENTS = new Set();
const PUBLIC_CHAT_IDLE_MS = 25 * 60 * 1000;
let PUBLIC_CHAT = [];
let lastPublicChatAt = 0;
const PLAYER_PROFILES_FILE = path.resolve(__dirname, 'player-profiles.json');
const VISITORS_FILE = path.resolve(__dirname, 'visitors-log.json');
const OWNER_AUTH_FILE = path.resolve(__dirname, 'owner-auth.json');
const LEADERBOARD_FILE = path.resolve(__dirname, 'chess-leaderboard.json');
const BOT_SERVERS_FILE = path.resolve(__dirname, 'bot-servers.json');
const ASK_QUESTIONS_FILE = path.resolve(__dirname, 'ask-questions.json');
const IP_NAMES = new Map();
const VISITORS = new Map();
const OWNER_SESSIONS = new Map();
const USER_ACCOUNTS_FILE = path.resolve(__dirname, 'user-accounts.json');
const USER_ACCOUNTS = new Map();
const USER_SESSIONS = new Map();
const AUTH_ATTEMPTS_BY_IP = new Map();
const LEADERBOARD = new Map();
const REPORTED_MATCH_IDS = new Set();
let BOT_SERVERS_STATE = { serverCount: 0, totalMembers: 0, updatedAt: 0, servers: [] };
let ASK_QUESTIONS = [];
const QUESTION_LAST_SENT_BY_IP = new Map();
let claimedOwnerAuth = null;

try {
  if (fs.existsSync(USER_ACCOUNTS_FILE)) {
    const raw = JSON.parse(fs.readFileSync(USER_ACCOUNTS_FILE, 'utf8'));
    for (const [key, acc] of Object.entries(raw || {})) {
      if (acc && typeof acc.username === 'string' && typeof acc.passwordSalt === 'string' && typeof acc.passwordHash === 'string') {
        const lower = key.toLowerCase();
        USER_ACCOUNTS.set(lower, {
          username: acc.username.slice(0, 24),
          usernameLower: lower,
          passwordSalt: acc.passwordSalt,
          passwordHash: acc.passwordHash,
          createdAt: Number(acc.createdAt) || Date.now(),
          lastLoginAt: Number(acc.lastLoginAt) || Date.now(),
        });
      }
    }
  }
} catch {}

function saveUserAccountsToDisk() {
  try {
    fs.writeFileSync(USER_ACCOUNTS_FILE, JSON.stringify(Object.fromEntries(USER_ACCOUNTS.entries()), null, 2), 'utf8');
  } catch {}
}

const AI_CHATS_FILE = path.resolve(__dirname, 'ai-chats.json');
const AI_CHATS = new Map();
const AI_RATE_BY_OWNER = new Map();
let cachedGeminiClient = null;
let cachedGeminiKey = '';

function getGeminiClient() {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;
  if (!cachedGeminiClient || cachedGeminiKey !== apiKey) {
    cachedGeminiKey = apiKey;
    cachedGeminiClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedGeminiClient;
}

function normalizeAiProvider(val) {
  return val === 'claude' || val === 'grok' ? val : 'gemini';
}

let cachedGroqModel = '';
let cachedGroqModelAt = 0;

function pickBestGroqChatModel(ids) {
  const chatIds = ids.filter((id) => id && !/whisper|tts|orpheus|guard|safeguard|embed|playai|distil|compound/i.test(id));
  if (!chatIds.length) return '';
  const preferred = [
    'openai/gpt-oss-120b',
    'openai/gpt-oss-20b',
    'qwen/qwen3-32b',
    'meta-llama/llama-4-maverick-17b-128e-instruct',
    'meta-llama/llama-4-scout-17b-16e-instruct',
  ];
  for (const p of preferred) {
    if (chatIds.includes(p)) return p;
  }
  return chatIds.find((id) => /gpt-oss/i.test(id)) || chatIds.find((id) => /qwen/i.test(id)) || chatIds.find((id) => /llama/i.test(id)) || chatIds[0];
}

async function resolveLiveGroqModel(apiKey, forceRefresh) {
  const envModel = (process.env.GROQ_MODEL || '').trim();
  if (envModel && !forceRefresh) return envModel;
  const now = Date.now();
  if (!forceRefresh && cachedGroqModel && now - cachedGroqModelAt < 10 * 60 * 1000) return cachedGroqModel;
  try {
    const r = await fetch('https://api.groq.com/openai/v1/models', {
      headers: { Authorization: 'Bearer ' + apiKey },
      signal: AbortSignal.timeout(8000),
    });
    if (r.ok) {
      const json = await r.json().catch(() => ({}));
      const ids = Array.isArray(json.data) ? json.data.filter((m) => m && typeof m.id === 'string' && m.active !== false).map((m) => m.id) : [];
      const best = pickBestGroqChatModel(ids);
      if (best) {
        cachedGroqModel = best;
        cachedGroqModelAt = now;
        return best;
      }
    }
  } catch {}
  return envModel || 'openai/gpt-oss-120b';
}

function resolveCloudflareOrClaudeConfig() {
  const cfAccountId = (process.env.CLOUDFLARE_ACCOUNT_ID || '').trim();
  const cfToken = (process.env.CLOUDFLARE_API_TOKEN || '').trim();
  const anthropicKey = (process.env.ANTHROPIC_API_KEY || '').trim();
  const hasCfEnv = Boolean(cfAccountId || cfToken);
  const useCloudflare = hasCfEnv || !anthropicKey;
  if (useCloudflare) {
    const model = (process.env.CLOUDFLARE_MODEL || '').trim() || '@cf/meta/llama-3.1-8b-instruct';
    return {
      isCloudflare: true,
      accountId: cfAccountId,
      apiKey: cfToken,
      model,
      label: 'Cloudflare',
      subtitle: 'Workers AI · ' + model,
      configured: Boolean(cfAccountId && cfToken),
      envName: !cfAccountId ? 'CLOUDFLARE_ACCOUNT_ID' : 'CLOUDFLARE_API_TOKEN',
    };
  }
  const model = (process.env.CLAUDE_MODEL || '').trim() || 'claude-sonnet-5-6';
  return {
    isCloudflare: false,
    accountId: '',
    apiKey: anthropicKey,
    model,
    label: 'Claude',
    subtitle: 'Anthropic · ' + model,
    configured: Boolean(anthropicKey),
    envName: 'ANTHROPIC_API_KEY',
  };
}

function resolveGrokOrGroqConfig() {
  const groqKeyEnv = (process.env.GROQ_API_KEY || process.env.GROQ_API_KEY_1 || '').trim();
  const xaiKeyEnv = (process.env.XAI_API_KEY || '').trim();
  const useGroq = Boolean(groqKeyEnv) || xaiKeyEnv.startsWith('gsk_');
  if (useGroq) {
    const model = (process.env.GROQ_MODEL || '').trim() || cachedGroqModel || 'openai/gpt-oss-120b';
    return {
      isGroq: true,
      apiKey: groqKeyEnv || xaiKeyEnv,
      endpoint: 'https://api.groq.com/openai/v1/chat/completions',
      model,
      label: 'Groq',
      subtitle: 'GroqCloud · ' + model,
      envName: groqKeyEnv ? 'GROQ_API_KEY' : 'XAI_API_KEY',
    };
  }
  const model = (process.env.GROK_MODEL || '').trim() || 'grok-4.7';
  return {
    isGroq: false,
    apiKey: xaiKeyEnv,
    endpoint: 'https://api.x.ai/v1/chat/completions',
    model,
    label: 'Grok',
    subtitle: 'xAI · ' + model,
    envName: 'XAI_API_KEY',
  };
}

function getAiProvidersStatus() {
  const second = resolveCloudflareOrClaudeConfig();
  const third = resolveGrokOrGroqConfig();
  return {
    gemini: {
      id: 'gemini',
      label: 'Gemini',
      subtitle: 'Google · gemini-3.5-flash-lite',
      configured: Boolean((process.env.GEMINI_API_KEY || '').trim()),
    },
    claude: {
      id: 'claude',
      label: second.label,
      subtitle: second.subtitle,
      configured: second.configured,
    },
    grok: {
      id: 'grok',
      label: third.label,
      subtitle: third.subtitle,
      configured: Boolean(third.apiKey),
    },
  };
}

const AI_PERSONALITY_ORDER = ['funny', 'casual', 'friendly', 'roaster', 'professional', 'chaotic'];
const AI_PERSONALITY_META = {
  funny: {
    id: 'funny', label: 'Funny', short: 'Funny', emoji: '😂',
    tagline: 'Sharp punchlines, deadpan wit, and snappy 1-2 line comebacks.',
    vibe: 'Comedy Club Regular',
    prompt: 'Sharp comedy mode. Prioritize clever punchlines, deadpan observations, and snappy comebacks in 1-2 tight lines while still actually answering what they said.',
  },
  casual: {
    id: 'casual', label: 'Casual', short: 'Casual', emoji: '😎',
    tagline: 'Relaxed everyday Discord vibe with effortless dry humor.',
    vibe: 'Chill Channel Member',
    prompt: 'Relaxed everyday Discord vibe. Short, effortless, dry humor when it fits. Talk like a normal chill member in the channel.',
  },
  friendly: {
    id: 'friendly', label: 'Friendly', short: 'Friendly', emoji: '🤝',
    tagline: 'Warm, supportive friend energy — still witty, never cheesy.',
    vibe: 'Good Vibes Friend',
    prompt: 'Warm, wholesome, genuinely supportive friend energy — still witty and fun, never cheesy or overly formal.',
  },
  roaster: {
    id: 'roaster', label: 'Roaster', short: 'Roaster', emoji: '🔥',
    tagline: 'Cheeky, playful burns like close friends teasing each other.',
    vibe: 'Harmless Roast Battle',
    prompt: 'Playful roast battle mode. Drop cheeky, witty sarcasm and light friendly burns like close Discord friends teasing each other. Keep it completely harmless — never target appearance, health, family, trauma, or protected traits.',
  },
  professional: {
    id: 'professional', label: 'Professional', short: 'Pro', emoji: '💼',
    tagline: 'Clear, crisp, composed answers with zero robotic filler.',
    vibe: 'Straight-to-the-Point',
    prompt: 'Clear, crisp, composed, and accurate. Minimal slang and minimal emojis; get straight to the point without robotic filler.',
  },
  chaotic: {
    id: 'chaotic', label: 'Chaotic / Meme', short: 'Chaotic', emoji: '🤪',
    tagline: 'Dramatic reactions, absurd one-liners, pure Discord meme energy.',
    vibe: 'Unhinged-but-Friendly',
    prompt: 'Unhinged-but-friendly Discord meme energy. Dramatic reactions, absurd one-liners, and chaotic comedic timing while still making sense and staying respectful.',
  },
};

function normalizeAiPersonality(val) {
  const s = typeof val === 'string' ? val.trim().toLowerCase() : '';
  if (AI_PERSONALITY_ORDER.includes(s)) return s;
  if (s === 'pro' || s === 'serious' || s === 'formal') return 'professional';
  if (s === 'chill' || s === 'normal') return 'casual';
  if (s === 'warm' || s === 'nice' || s === 'kind') return 'friendly';
  if (s === 'roast' || s === 'savage') return 'roaster';
  if (s === 'meme' || s === 'chaos' || s === 'unhinged') return 'chaotic';
  if (s === 'comedy' || s === 'joke' || s === 'humor') return 'funny';
  return 'funny';
}

function normalizeAiChatThread(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (typeof raw.id !== 'string' || !raw.id.trim() || typeof raw.ownerKey !== 'string' || !raw.ownerKey.trim()) return null;
  const messages = Array.isArray(raw.messages)
    ? raw.messages
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.text === 'string')
        .slice(-100)
        .map((m) => ({
          id: typeof m.id === 'string' && m.id ? m.id.slice(0, 32) : crypto.randomBytes(6).toString('hex'),
          role: m.role,
          text: m.text.slice(0, 12000),
          provider: m.role === 'assistant' ? normalizeAiProvider(m.provider) : undefined,
          personality: m.role === 'assistant' && m.personality ? normalizeAiPersonality(m.personality) : undefined,
          createdAt: Number(m.createdAt) || Date.now(),
        }))
    : [];
  return {
    id: raw.id.slice(0, 48),
    ownerKey: raw.ownerKey.slice(0, 96),
    username: typeof raw.username === 'string' && raw.username.trim() ? raw.username.trim().slice(0, 24) : null,
    ip: typeof raw.ip === 'string' ? raw.ip.slice(0, 64) : '',
    title: typeof raw.title === 'string' && raw.title.trim() ? raw.title.trim().slice(0, 64) : 'New Chat',
    lastProvider: normalizeAiProvider(raw.lastProvider),
    lastPersonality: raw.lastPersonality ? normalizeAiPersonality(raw.lastPersonality) : 'funny',
    messages,
    createdAt: Number(raw.createdAt) || Date.now(),
    updatedAt: Number(raw.updatedAt) || Date.now(),
  };
}

try {
  if (fs.existsSync(AI_CHATS_FILE)) {
    const raw = JSON.parse(fs.readFileSync(AI_CHATS_FILE, 'utf8'));
    if (Array.isArray(raw)) {
      for (const item of raw) {
        const normalized = normalizeAiChatThread(item);
        if (normalized) AI_CHATS.set(normalized.id, normalized);
      }
    }
  }
} catch {}

function saveAiChatsToDisk() {
  try {
    const arr = Array.from(AI_CHATS.values()).sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 200);
    fs.writeFileSync(AI_CHATS_FILE, JSON.stringify(arr, null, 2), 'utf8');
  } catch {}
}

try {
  if (fs.existsSync(OWNER_AUTH_FILE)) {
    const parsed = JSON.parse(fs.readFileSync(OWNER_AUTH_FILE, 'utf8'));
    if (parsed && typeof parsed.salt === 'string' && typeof parsed.hash === 'string') {
      claimedOwnerAuth = { salt: parsed.salt, hash: parsed.hash };
    }
  }
} catch {}

try {
  if (fs.existsSync(PLAYER_PROFILES_FILE)) {
    const raw = JSON.parse(fs.readFileSync(PLAYER_PROFILES_FILE, 'utf8'));
    for (const [ip, name] of Object.entries(raw || {})) {
      if (typeof name === 'string' && name.trim()) {
        IP_NAMES.set(ip, name.trim().slice(0, 24));
      }
    }
  }
} catch {}

try {
  if (fs.existsSync(VISITORS_FILE)) {
    const raw = JSON.parse(fs.readFileSync(VISITORS_FILE, 'utf8'));
    for (const [ip, entry] of Object.entries(raw || {})) {
      if (entry && typeof entry.ip === 'string') {
        VISITORS.set(ip, {
          ip: entry.ip,
          name: typeof entry.name === 'string' ? entry.name.slice(0, 24) : null,
          visits: typeof entry.visits === 'number' ? entry.visits : 1,
          firstSeenAt: typeof entry.firstSeenAt === 'number' ? entry.firstSeenAt : Date.now(),
          lastSeenAt: typeof entry.lastSeenAt === 'number' ? entry.lastSeenAt : Date.now(),
          lastPath: typeof entry.lastPath === 'string' ? entry.lastPath.slice(0, 120) : '/',
          userAgent: typeof entry.userAgent === 'string' ? entry.userAgent.slice(0, 140) : '',
        });
      }
    }
  }
} catch {}

for (const [ip, name] of IP_NAMES.entries()) {
  if (!VISITORS.has(ip)) {
    const now = Date.now();
    VISITORS.set(ip, {
      ip,
      name,
      visits: 1,
      firstSeenAt: now,
      lastSeenAt: now,
      lastPath: '/',
      userAgent: 'Saved player profile',
    });
  }
}

function saveProfilesToDisk() {
  try {
    fs.writeFileSync(PLAYER_PROFILES_FILE, JSON.stringify(Object.fromEntries(IP_NAMES.entries()), null, 2), 'utf8');
  } catch {}
}

function saveVisitorsToDisk() {
  try {
    fs.writeFileSync(VISITORS_FILE, JSON.stringify(Object.fromEntries(VISITORS.entries()), null, 2), 'utf8');
  } catch {}
}

function saveOwnerAuthToDisk(record) {
  try {
    fs.writeFileSync(OWNER_AUTH_FILE, JSON.stringify(record, null, 2), 'utf8');
  } catch {}
}

try {
  if (fs.existsSync(LEADERBOARD_FILE)) {
    const raw = JSON.parse(fs.readFileSync(LEADERBOARD_FILE, 'utf8'));
    for (const [k, row] of Object.entries(raw || {})) {
      if (row && typeof row.name === 'string' && row.name.trim()) {
        LEADERBOARD.set(k, {
          playerKey: k,
          name: row.name.slice(0, 40),
          discordId: typeof row.discordId === 'string' ? row.discordId : null,
          wins: Number(row.wins) || 0,
          losses: Number(row.losses) || 0,
          draws: Number(row.draws) || 0,
          points: Number(row.points) || 0,
          gamesPlayed: Number(row.gamesPlayed) || 0,
          updatedAt: Number(row.updatedAt) || Date.now(),
        });
      }
    }
  }
} catch {}

function saveLeaderboardToDisk() {
  try {
    fs.writeFileSync(LEADERBOARD_FILE, JSON.stringify(Object.fromEntries(LEADERBOARD.entries()), null, 2), 'utf8');
  } catch {}
}

function normalizeBotServersSnapshot(payload) {
  const rawList = Array.isArray(payload?.servers) ? payload.servers : [];
  const seen = new Set();
  const servers = [];
  for (const item of rawList) {
    if (!item || typeof item !== 'object') continue;
    const id = String(item.id || '').replace(/[^0-9]/g, '').slice(0, 24);
    const name = String(item.name || '').trim().slice(0, 100);
    if (!name) continue;
    const dedupeKey = id || name.toLowerCase();
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);
    const memberCount = Math.max(0, Math.floor(Number(item.memberCount) || 0));
    const joinedAt = Number(item.joinedAt) > 0 ? Math.floor(Number(item.joinedAt)) : null;
    servers.push({ id, name, memberCount, joinedAt });
    if (servers.length >= 500) break;
  }
  servers.sort((a, b) => (b.memberCount - a.memberCount) || a.name.localeCompare(b.name));
  const declaredCount = Math.max(0, Math.floor(Number(payload?.serverCount) || 0));
  const serverCount = servers.length > 0 ? servers.length : declaredCount;
  const computedMembers = servers.reduce((sum, s) => sum + s.memberCount, 0);
  const declaredMembers = Math.max(0, Math.floor(Number(payload?.totalMembers) || 0));
  const totalMembers = servers.length > 0 ? computedMembers : declaredMembers;
  const updatedAt = Number(payload?.updatedAt) > 0 ? Math.floor(Number(payload.updatedAt)) : Date.now();
  return { serverCount, totalMembers, updatedAt, servers };
}

try {
  if (fs.existsSync(BOT_SERVERS_FILE)) {
    const raw = JSON.parse(fs.readFileSync(BOT_SERVERS_FILE, 'utf8'));
    if (raw && typeof raw === 'object') {
      BOT_SERVERS_STATE = normalizeBotServersSnapshot(raw);
    }
  }
} catch {}

function saveBotServersToDisk() {
  try {
    fs.writeFileSync(BOT_SERVERS_FILE, JSON.stringify(BOT_SERVERS_STATE, null, 2), 'utf8');
  } catch {}
}

try {
  if (fs.existsSync(ASK_QUESTIONS_FILE)) {
    const raw = JSON.parse(fs.readFileSync(ASK_QUESTIONS_FILE, 'utf8'));
    if (Array.isArray(raw)) {
      ASK_QUESTIONS = raw
        .filter((q) => q && typeof q.id === 'string' && typeof q.message === 'string')
        .slice(-200)
        .map((q) => ({
          id: q.id.slice(0, 32),
          sender: typeof q.sender === 'string' && q.sender.trim() ? q.sender.trim().slice(0, 80) : 'Anonymous Visitor',
          message: q.message.slice(0, 1000),
          ip: typeof q.ip === 'string' ? q.ip.slice(0, 64) : '',
          createdAt: Number(q.createdAt) || Date.now(),
          deliveredAt: typeof q.deliveredAt === 'number' && q.deliveredAt > 0 ? q.deliveredAt : null,
          deliveredTo: Array.isArray(q.deliveredTo) ? q.deliveredTo.map((x) => String(x).slice(0, 64)).slice(0, 10) : [],
        }));
    }
  }
} catch {}

function saveQuestionsToDisk() {
  try {
    fs.writeFileSync(ASK_QUESTIONS_FILE, JSON.stringify(ASK_QUESTIONS.slice(-200), null, 2), 'utf8');
  } catch {}
}

let pgPool = null;
let storageMode = 'disk';
const UPSTASH_URL = (process.env.UPSTASH_REDIS_REST_URL || '').trim().replace(/\/+$/, '');
const UPSTASH_TOKEN = (process.env.UPSTASH_REDIS_REST_TOKEN || '').trim();

async function upstashCmd(args) {
  if (!UPSTASH_URL || !UPSTASH_TOKEN) return null;
  const res = await fetch(UPSTASH_URL, {
    method: 'POST',
    headers: {
      Authorization: 'Bearer ' + UPSTASH_TOKEN,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(args),
  });
  if (!res.ok) throw new Error('Upstash HTTP ' + res.status);
  return await res.json();
}

async function initPersistentStorage() {
  const dbUrl = (process.env.DATABASE_URL || '').trim();
  if (dbUrl) {
    try {
      const pgMod = await import('pg');
      const Pool = pgMod.Pool || pgMod.default?.Pool;
      const useSsl = process.env.DATABASE_SSL !== 'false' && !dbUrl.includes('localhost') && !dbUrl.includes('127.0.0.1');
      pgPool = new Pool({
        connectionString: dbUrl,
        ssl: useSsl ? { rejectUnauthorized: false } : false,
      });
      await pgPool.query(`
        CREATE TABLE IF NOT EXISTS tie_profiles (
          ip TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          updated_at BIGINT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tie_visitors (
          ip TEXT PRIMARY KEY,
          name TEXT,
          visits INTEGER NOT NULL DEFAULT 1,
          first_seen_at BIGINT NOT NULL,
          last_seen_at BIGINT NOT NULL,
          last_path TEXT NOT NULL DEFAULT '/',
          user_agent TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS tie_leaderboard (
          player_key TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          discord_id TEXT,
          wins INTEGER NOT NULL DEFAULT 0,
          losses INTEGER NOT NULL DEFAULT 0,
          draws INTEGER NOT NULL DEFAULT 0,
          points INTEGER NOT NULL DEFAULT 0,
          games_played INTEGER NOT NULL DEFAULT 0,
          updated_at BIGINT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tie_bot_servers (
          id TEXT PRIMARY KEY,
          payload TEXT NOT NULL,
          updated_at BIGINT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tie_questions (
          id TEXT PRIMARY KEY,
          sender TEXT NOT NULL,
          message TEXT NOT NULL,
          ip TEXT NOT NULL DEFAULT '',
          created_at BIGINT NOT NULL,
          delivered_at BIGINT,
          delivered_to TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE IF NOT EXISTS tie_accounts (
          username_lower TEXT PRIMARY KEY,
          username TEXT NOT NULL,
          password_salt TEXT NOT NULL,
          password_hash TEXT NOT NULL,
          created_at BIGINT NOT NULL,
          last_login_at BIGINT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tie_user_sessions (
          token_hash TEXT PRIMARY KEY,
          username_lower TEXT NOT NULL,
          expires_at BIGINT NOT NULL,
          created_at BIGINT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tie_ai_chats (
          id TEXT PRIMARY KEY,
          owner_key TEXT NOT NULL,
          username TEXT,
          ip TEXT NOT NULL DEFAULT '',
          title TEXT NOT NULL,
          messages TEXT NOT NULL DEFAULT '[]',
          created_at BIGINT NOT NULL,
          updated_at BIGINT NOT NULL
        );
      `);
      const profRes = await pgPool.query('SELECT ip, name FROM tie_profiles');
      for (const row of profRes.rows) {
        if (row.ip && row.name) IP_NAMES.set(row.ip, String(row.name).slice(0, 24));
      }
      const visRes = await pgPool.query('SELECT ip, name, visits, first_seen_at, last_seen_at, last_path, user_agent FROM tie_visitors');
      for (const row of visRes.rows) {
        VISITORS.set(row.ip, {
          ip: row.ip,
          name: row.name ? String(row.name).slice(0, 24) : (IP_NAMES.get(row.ip) || null),
          visits: Number(row.visits) || 1,
          firstSeenAt: Number(row.first_seen_at) || Date.now(),
          lastSeenAt: Number(row.last_seen_at) || Date.now(),
          lastPath: row.last_path || '/',
          userAgent: row.user_agent || '',
        });
      }
      const lbRes = await pgPool.query('SELECT player_key, name, discord_id, wins, losses, draws, points, games_played, updated_at FROM tie_leaderboard');
      for (const row of lbRes.rows) {
        if (!row.player_key || !row.name) continue;
        LEADERBOARD.set(row.player_key, {
          playerKey: row.player_key,
          name: String(row.name).slice(0, 40),
          discordId: row.discord_id || null,
          wins: Number(row.wins) || 0,
          losses: Number(row.losses) || 0,
          draws: Number(row.draws) || 0,
          points: Number(row.points) || 0,
          gamesPlayed: Number(row.games_played) || 0,
          updatedAt: Number(row.updated_at) || Date.now(),
        });
      }
      const srvRes = await pgPool.query("SELECT payload FROM tie_bot_servers WHERE id = 'latest'");
      if (srvRes.rows[0]?.payload) {
        try {
          BOT_SERVERS_STATE = normalizeBotServersSnapshot(JSON.parse(srvRes.rows[0].payload));
        } catch {}
      }
      const qRes = await pgPool.query('SELECT id, sender, message, ip, created_at, delivered_at, delivered_to FROM tie_questions ORDER BY created_at ASC LIMIT 200');
      if (qRes.rows.length > 0) {
        ASK_QUESTIONS = qRes.rows.map((row) => {
          let deliveredTo = [];
          try {
            const parsed = JSON.parse(row.delivered_to || '[]');
            if (Array.isArray(parsed)) deliveredTo = parsed.map((x) => String(x).slice(0, 64));
          } catch {}
          return {
            id: String(row.id).slice(0, 32),
            sender: String(row.sender || 'Anonymous Visitor').slice(0, 80),
            message: String(row.message || '').slice(0, 1000),
            ip: String(row.ip || '').slice(0, 64),
            createdAt: Number(row.created_at) || Date.now(),
            deliveredAt: row.delivered_at ? Number(row.delivered_at) : null,
            deliveredTo,
          };
        });
      }
      const accRes = await pgPool.query('SELECT username_lower, username, password_salt, password_hash, created_at, last_login_at FROM tie_accounts');
      for (const row of accRes.rows) {
        if (!row.username_lower || !row.username || !row.password_salt || !row.password_hash) continue;
        USER_ACCOUNTS.set(row.username_lower, {
          username: String(row.username).slice(0, 24),
          usernameLower: String(row.username_lower),
          passwordSalt: String(row.password_salt),
          passwordHash: String(row.password_hash),
          createdAt: Number(row.created_at) || Date.now(),
          lastLoginAt: Number(row.last_login_at) || Date.now(),
        });
      }
      const sessRes = await pgPool.query('SELECT token_hash, username_lower, expires_at, created_at FROM tie_user_sessions WHERE expires_at > $1', [Date.now()]);
      for (const row of sessRes.rows) {
        if (!row.token_hash || !row.username_lower) continue;
        USER_SESSIONS.set(row.token_hash, {
          tokenHash: String(row.token_hash),
          usernameLower: String(row.username_lower),
          expiresAt: Number(row.expires_at),
          createdAt: Number(row.created_at) || Date.now(),
        });
      }
      const aiRes = await pgPool.query('SELECT id, owner_key, username, ip, title, messages, created_at, updated_at FROM tie_ai_chats ORDER BY updated_at DESC LIMIT 200');
      for (const row of aiRes.rows) {
        let parsedMessages = [];
        try {
          const parsed = JSON.parse(row.messages || '[]');
          if (Array.isArray(parsed)) parsedMessages = parsed;
        } catch {}
        const normalized = normalizeAiChatThread({
          id: row.id,
          ownerKey: row.owner_key,
          username: row.username,
          ip: row.ip,
          title: row.title,
          messages: parsedMessages,
          createdAt: row.created_at,
          updatedAt: row.updated_at,
        });
        if (normalized) AI_CHATS.set(normalized.id, normalized);
      }
      storageMode = 'postgres';
      console.log('[Storage] Connected PostgreSQL (' + IP_NAMES.size + ' profiles, ' + VISITORS.size + ' visitors, ' + LEADERBOARD.size + ' leaderboard, ' + BOT_SERVERS_STATE.serverCount + ' bot servers, ' + ASK_QUESTIONS.length + ' questions, ' + USER_ACCOUNTS.size + ' accounts, ' + AI_CHATS.size + ' AI chats loaded)');
      return;
    } catch (err) {
      console.error('[Storage] PostgreSQL connection failed, falling back:', err);
      pgPool = null;
    }
  }

  if (UPSTASH_URL && UPSTASH_TOKEN) {
    try {
      const profData = await upstashCmd(['HGETALL', 'tie:profiles']);
      if (Array.isArray(profData?.result)) {
        for (let i = 0; i < profData.result.length; i += 2) {
          const ip = String(profData.result[i] || '');
          const name = String(profData.result[i + 1] || '');
          if (ip && name) IP_NAMES.set(ip, name.slice(0, 24));
        }
      }
      const visData = await upstashCmd(['HGETALL', 'tie:visitors']);
      if (Array.isArray(visData?.result)) {
        for (let i = 0; i < visData.result.length; i += 2) {
          const ip = String(visData.result[i] || '');
          const raw = String(visData.result[i + 1] || '');
          if (!ip || !raw) continue;
          try { VISITORS.set(ip, JSON.parse(raw)); } catch {}
        }
      }
      const lbData = await upstashCmd(['HGETALL', 'tie:leaderboard']);
      if (Array.isArray(lbData?.result)) {
        for (let i = 0; i < lbData.result.length; i += 2) {
          const key = String(lbData.result[i] || '');
          const raw = String(lbData.result[i + 1] || '');
          if (!key || !raw) continue;
          try { LEADERBOARD.set(key, JSON.parse(raw)); } catch {}
        }
      }
      const srvData = await upstashCmd(['GET', 'tie:bot_servers']);
      if (typeof srvData?.result === 'string' && srvData.result) {
        try {
          BOT_SERVERS_STATE = normalizeBotServersSnapshot(JSON.parse(srvData.result));
        } catch {}
      }
      const qData = await upstashCmd(['GET', 'tie:questions']);
      if (typeof qData?.result === 'string' && qData.result) {
        try {
          const parsed = JSON.parse(qData.result);
          if (Array.isArray(parsed)) ASK_QUESTIONS = parsed.slice(-200);
        } catch {}
      }
      const accData = await upstashCmd(['HGETALL', 'tie:accounts']);
      if (Array.isArray(accData?.result)) {
        for (let i = 0; i < accData.result.length; i += 2) {
          const key = String(accData.result[i] || '').toLowerCase();
          const raw = String(accData.result[i + 1] || '');
          if (!key || !raw) continue;
          try {
            const parsed = JSON.parse(raw);
            if (parsed && parsed.username && parsed.passwordSalt && parsed.passwordHash) {
              USER_ACCOUNTS.set(key, { ...parsed, usernameLower: key });
            }
          } catch {}
        }
      }
      const sessData = await upstashCmd(['HGETALL', 'tie:sessions']);
      if (Array.isArray(sessData?.result)) {
        const nowTs = Date.now();
        for (let i = 0; i < sessData.result.length; i += 2) {
          const tHash = String(sessData.result[i] || '');
          const raw = String(sessData.result[i + 1] || '');
          if (!tHash || !raw) continue;
          try {
            const parsed = JSON.parse(raw);
            if (parsed && parsed.expiresAt > nowTs && parsed.usernameLower) {
              USER_SESSIONS.set(tHash, { ...parsed, tokenHash: tHash });
            }
          } catch {}
        }
      }
      const aiData = await upstashCmd(['HGETALL', 'tie:ai_chats']);
      if (Array.isArray(aiData?.result)) {
        for (let i = 0; i < aiData.result.length; i += 2) {
          const raw = String(aiData.result[i + 1] || '');
          if (!raw) continue;
          try {
            const normalized = normalizeAiChatThread(JSON.parse(raw));
            if (normalized) AI_CHATS.set(normalized.id, normalized);
          } catch {}
        }
      }
      storageMode = 'upstash';
      console.log('[Storage] Connected Upstash Redis (' + IP_NAMES.size + ' profiles, ' + VISITORS.size + ' visitors, ' + LEADERBOARD.size + ' leaderboard, ' + BOT_SERVERS_STATE.serverCount + ' bot servers, ' + ASK_QUESTIONS.length + ' questions, ' + USER_ACCOUNTS.size + ' accounts, ' + AI_CHATS.size + ' AI chats loaded)');
      return;
    } catch (err) {
      console.error('[Storage] Upstash connection failed, falling back:', err);
    }
  }

  storageMode = 'disk';
}

function persistProfileToCloud(ip, name) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_profiles (ip, name, updated_at) VALUES ($1, $2, $3) ON CONFLICT (ip) DO UPDATE SET name = EXCLUDED.name, updated_at = EXCLUDED.updated_at',
        [ip, name, Date.now()]
      )
      .catch((err) => console.error('[Storage] Failed to save profile:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:profiles', ip, name]).catch(() => {});
  }
}

function persistVisitorToCloud(entry) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_visitors (ip, name, visits, first_seen_at, last_seen_at, last_path, user_agent) VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT (ip) DO UPDATE SET name = COALESCE(EXCLUDED.name, tie_visitors.name), visits = EXCLUDED.visits, last_seen_at = EXCLUDED.last_seen_at, last_path = EXCLUDED.last_path, user_agent = EXCLUDED.user_agent',
        [entry.ip, entry.name, entry.visits, entry.firstSeenAt, entry.lastSeenAt, entry.lastPath, entry.userAgent]
      )
      .catch((err) => console.error('[Storage] Failed to save visitor:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:visitors', entry.ip, JSON.stringify(entry)]).catch(() => {});
  }
}

function persistLeaderboardToCloud(entry) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_leaderboard (player_key, name, discord_id, wins, losses, draws, points, games_played, updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) ON CONFLICT (player_key) DO UPDATE SET name = EXCLUDED.name, discord_id = COALESCE(EXCLUDED.discord_id, tie_leaderboard.discord_id), wins = EXCLUDED.wins, losses = EXCLUDED.losses, draws = EXCLUDED.draws, points = EXCLUDED.points, games_played = EXCLUDED.games_played, updated_at = EXCLUDED.updated_at',
        [entry.playerKey, entry.name, entry.discordId, entry.wins, entry.losses, entry.draws, entry.points, entry.gamesPlayed, entry.updatedAt]
      )
      .catch((err) => console.error('[Storage] Failed to save leaderboard entry:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:leaderboard', entry.playerKey, JSON.stringify(entry)]).catch(() => {});
  }
}

function deleteLeaderboardFromCloud(playerKey) {
  if (pgPool) {
    pgPool
      .query('DELETE FROM tie_leaderboard WHERE player_key = $1', [playerKey])
      .catch((err) => console.error('[Storage] Failed to delete leaderboard entry:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HDEL', 'tie:leaderboard', playerKey]).catch(() => {});
  }
}

function clearLeaderboardInCloud() {
  if (pgPool) {
    pgPool
      .query('DELETE FROM tie_leaderboard')
      .catch((err) => console.error('[Storage] Failed to clear leaderboard:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['DEL', 'tie:leaderboard']).catch(() => {});
  }
}

function persistBotServersToCloud(snapshot) {
  const serialized = JSON.stringify(snapshot);
  if (pgPool) {
    pgPool
      .query(
        "INSERT INTO tie_bot_servers (id, payload, updated_at) VALUES ('latest', $1, $2) ON CONFLICT (id) DO UPDATE SET payload = EXCLUDED.payload, updated_at = EXCLUDED.updated_at",
        [serialized, snapshot.updatedAt || Date.now()]
      )
      .catch((err) => console.error('[Storage] Failed to save bot servers:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['SET', 'tie:bot_servers', serialized]).catch(() => {});
  }
}

function persistQuestionToCloud(entry) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_questions (id, sender, message, ip, created_at, delivered_at, delivered_to) VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT (id) DO UPDATE SET delivered_at = EXCLUDED.delivered_at, delivered_to = EXCLUDED.delivered_to',
        [entry.id, entry.sender, entry.message, entry.ip, entry.createdAt, entry.deliveredAt, JSON.stringify(entry.deliveredTo)]
      )
      .catch((err) => console.error('[Storage] Failed to save question:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['SET', 'tie:questions', JSON.stringify(ASK_QUESTIONS.slice(-200))]).catch(() => {});
  }
}

function persistUserAccountToCloud(account) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_accounts (username_lower, username, password_salt, password_hash, created_at, last_login_at) VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (username_lower) DO UPDATE SET username = EXCLUDED.username, password_salt = EXCLUDED.password_salt, password_hash = EXCLUDED.password_hash, last_login_at = EXCLUDED.last_login_at',
        [account.usernameLower, account.username, account.passwordSalt, account.passwordHash, account.createdAt, account.lastLoginAt]
      )
      .catch((err) => console.error('[Storage] Failed to save user account:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:accounts', account.usernameLower, JSON.stringify(account)]).catch(() => {});
  }
}

function persistUserSessionToCloud(session) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_user_sessions (token_hash, username_lower, expires_at, created_at) VALUES ($1, $2, $3, $4) ON CONFLICT (token_hash) DO UPDATE SET expires_at = EXCLUDED.expires_at',
        [session.tokenHash, session.usernameLower, session.expiresAt, session.createdAt]
      )
      .catch((err) => console.error('[Storage] Failed to save user session:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:sessions', session.tokenHash, JSON.stringify(session)]).catch(() => {});
  }
}

function deleteUserSessionFromCloud(tokenHash) {
  if (pgPool) {
    pgPool
      .query('DELETE FROM tie_user_sessions WHERE token_hash = $1', [tokenHash])
      .catch((err) => console.error('[Storage] Failed to delete user session:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HDEL', 'tie:sessions', tokenHash]).catch(() => {});
  }
}

function persistAiChatToCloud(thread) {
  if (pgPool) {
    pgPool
      .query(
        'INSERT INTO tie_ai_chats (id, owner_key, username, ip, title, messages, created_at, updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8) ON CONFLICT (id) DO UPDATE SET owner_key = EXCLUDED.owner_key, username = COALESCE(EXCLUDED.username, tie_ai_chats.username), ip = EXCLUDED.ip, title = EXCLUDED.title, messages = EXCLUDED.messages, updated_at = EXCLUDED.updated_at',
        [thread.id, thread.ownerKey, thread.username, thread.ip, thread.title, JSON.stringify(thread.messages.slice(-100)), thread.createdAt, thread.updatedAt]
      )
      .catch((err) => console.error('[Storage] Failed to save AI chat:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HSET', 'tie:ai_chats', thread.id, JSON.stringify(thread)]).catch(() => {});
  }
}

function deleteAiChatFromCloud(threadId) {
  if (pgPool) {
    pgPool
      .query('DELETE FROM tie_ai_chats WHERE id = $1', [threadId])
      .catch((err) => console.error('[Storage] Failed to delete AI chat:', err));
  } else if (storageMode === 'upstash') {
    upstashCmd(['HDEL', 'tie:ai_chats', threadId]).catch(() => {});
  }
}

function getAiChatOwner(req) {
  const ip = getClientIp(req);
  const auth = getAuthenticatedUser(req);
  if (auth) {
    return { ownerKey: 'user:' + auth.account.usernameLower, ownerType: 'account', username: auth.account.username, ip, viaCookie: auth.viaCookie };
  }
  return { ownerKey: 'ip:' + ip, ownerType: 'ip', username: null, ip, viaCookie: false };
}

function checkAiRateLimit(ownerKey) {
  const now = Date.now();
  const cur = AI_RATE_BY_OWNER.get(ownerKey);
  if (!cur || now > cur.resetAt) {
    AI_RATE_BY_OWNER.set(ownerKey, { count: 1, resetAt: now + 5 * 60 * 1000 });
    return true;
  }
  if (cur.count >= 30) return false;
  cur.count += 1;
  return true;
}

function hasValidBotSyncKey(req) {
  const configuredKey = typeof process.env.BOT_SYNC_KEY === 'string' ? process.env.BOT_SYNC_KEY.trim() : '';
  if (!configuredKey) return true;
  const authHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization : '';
  const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const altKey = typeof req.headers['x-bot-sync-key'] === 'string' ? req.headers['x-bot-sync-key'].trim() : '';
  return safeEqualText(bearer || altKey, configuredKey);
}

function isIgnoredLeaderboardName(name) {
  if (!name) return true;
  const norm = String(name).trim().toLowerCase();
  return !norm || norm === 'tie ai' || norm === 'tie ai 🤖' || norm === 'waiting for opponent...';
}

function updateLeaderboardPlayer(rawName, discordId, outcome) {
  if (isIgnoredLeaderboardName(rawName)) return;
  const cleanName = String(rawName).trim().slice(0, 40);
  const playerKey = cleanName.toLowerCase();
  const now = Date.now();
  const existing = LEADERBOARD.get(playerKey) || {
    playerKey,
    name: cleanName,
    discordId: discordId || null,
    wins: 0,
    losses: 0,
    draws: 0,
    points: 0,
    gamesPlayed: 0,
    updatedAt: now,
  };
  existing.name = cleanName;
  if (discordId) existing.discordId = String(discordId);
  existing.gamesPlayed += 1;
  if (outcome === 'win') {
    existing.wins += 1;
    existing.points += 3;
  } else if (outcome === 'draw') {
    existing.draws += 1;
    existing.points += 1;
  } else {
    existing.losses += 1;
  }
  existing.updatedAt = now;
  LEADERBOARD.set(playerKey, existing);
  persistLeaderboardToCloud(existing);
}

function recordMatchResultToLeaderboard({ whiteName, blackName, whiteId = null, blackId = null, winnerSide }) {
  if (winnerSide === 'draw') {
    updateLeaderboardPlayer(whiteName, whiteId, 'draw');
    updateLeaderboardPlayer(blackName, blackId, 'draw');
  } else if (winnerSide === 'w') {
    updateLeaderboardPlayer(whiteName, whiteId, 'win');
    updateLeaderboardPlayer(blackName, blackId, 'loss');
  } else {
    updateLeaderboardPlayer(blackName, blackId, 'win');
    updateLeaderboardPlayer(whiteName, whiteId, 'loss');
  }
  saveLeaderboardToDisk();
}

function maybeRecordFinishedRoom(room) {
  if (!room.finished || room.statsRecorded) return;
  if (room.mode === 'pvp' && (!room.white.joined || !room.black.joined)) return;
  if (room.mode === 'ai' && !room.white.joined) return;
  room.statsRecorded = true;
  const winnerSide = !room.winnerName ? 'draw' : (room.winnerName === room.white.name ? 'w' : 'b');
  recordMatchResultToLeaderboard({
    whiteName: room.white.name,
    blackName: room.black.name,
    whiteId: room.white.id,
    blackId: room.black.id,
    winnerSide,
  });
}

function getLeaderboardRows(limit = 50) {
  return Array.from(LEADERBOARD.values())
    .sort((a, b) => {
      if (b.points !== a.points) return b.points - a.points;
      if (b.wins !== a.wins) return b.wins - a.wins;
      const rateA = a.gamesPlayed > 0 ? a.wins / a.gamesPlayed : 0;
      const rateB = b.gamesPlayed > 0 ? b.wins / b.gamesPlayed : 0;
      if (rateB !== rateA) return rateB - rateA;
      if (b.gamesPlayed !== a.gamesPlayed) return b.gamesPlayed - a.gamesPlayed;
      return b.updatedAt - a.updatedAt;
    })
    .slice(0, limit)
    .map((entry, idx) => ({
      rank: idx + 1,
      ...entry,
      winRate: entry.gamesPlayed > 0 ? Math.round((entry.wins / entry.gamesPlayed) * 100) : 0,
    }));
}

function getClientIp(req) {
  const fwd = req.headers['x-forwarded-for'];
  const first = Array.isArray(fwd) ? fwd[0] : typeof fwd === 'string' ? fwd.split(',')[0] : '';
  return (first || req.ip || req.socket.remoteAddress || 'unknown').trim();
}

function recordVisitor(req, explicitName = null, customPath = null) {
  const ip = getClientIp(req);
  if (!ip || ip === 'unknown') return;

  const now = Date.now();
  const ua = typeof req.headers['user-agent'] === 'string' ? req.headers['user-agent'].slice(0, 140) : '';
  const seenPath = (customPath || req.originalUrl || req.path || '/').slice(0, 120);
  const existing = VISITORS.get(ip);
  const profileName = (explicitName && explicitName.trim()) || IP_NAMES.get(ip) || (existing && existing.name) || null;

  if (!existing) {
    const fresh = {
      ip,
      name: profileName,
      visits: 1,
      firstSeenAt: now,
      lastSeenAt: now,
      lastPath: seenPath,
      userAgent: ua,
    };
    VISITORS.set(ip, fresh);
    console.log('[Visitor] New IP:', ip, profileName ? '(' + profileName + ')' : '');
    saveVisitorsToDisk();
    persistVisitorToCloud(fresh);
    return;
  }

  const shouldCountVisit = now - existing.lastSeenAt > 60 * 1000;
  const nameChanged = Boolean(profileName && profileName !== existing.name);
  existing.lastSeenAt = now;
  if (profileName) existing.name = profileName;
  if (seenPath && !seenPath.startsWith('/api/admin')) existing.lastPath = seenPath;
  if (ua) existing.userAgent = ua;
  if (shouldCountVisit) existing.visits += 1;

  if (shouldCountVisit || nameChanged) {
    if (nameChanged) console.log('[Visitor] Updated:', ip, '->', profileName);
    saveVisitorsToDisk();
    persistVisitorToCloud(existing);
  }
}

function safeEqualText(a, b) {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function hashOwnerPassword(password, salt) {
  const useSalt = salt || crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, useSalt, 64).toString('hex');
  return { salt: useSalt, hash: derived };
}

function verifyOwnerPassword(password) {
  const envKey = typeof process.env.ADMIN_KEY === 'string' ? process.env.ADMIN_KEY.trim() : '';
  if (envKey) return safeEqualText(password, envKey);
  if (!claimedOwnerAuth) return false;
  const candidate = hashOwnerPassword(password, claimedOwnerAuth.salt);
  return safeEqualText(candidate.hash, claimedOwnerAuth.hash);
}

function createOwnerSession() {
  const token = crypto.randomBytes(32).toString('hex');
  OWNER_SESSIONS.set(token, Date.now() + 24 * 60 * 60 * 1000);
  return token;
}

function isValidOwnerBearer(req) {
  const auth = typeof req.headers.authorization === 'string' ? req.headers.authorization : '';
  if (!auth.startsWith('Bearer ')) return false;
  const token = auth.slice(7).trim();
  const exp = OWNER_SESSIONS.get(token);
  if (!exp) return false;
  if (Date.now() > exp) {
    OWNER_SESSIONS.delete(token);
    return false;
  }
  return true;
}

const USER_SESSION_COOKIE = 'tie_session';
const SHORT_SESSION_MS = 24 * 60 * 60 * 1000;
const REMEMBER_SESSION_MS = 365 * 24 * 60 * 60 * 1000;
const AUTH_USERNAME_REGEX = /^[A-Za-z0-9_.-]{3,24}$/;

function sha256Hex(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}

function parseCookies(req) {
  const header = typeof req.headers.cookie === 'string' ? req.headers.cookie : '';
  const out = {};
  if (!header) return out;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (key) {
      try { out[key] = decodeURIComponent(val); } catch { out[key] = val; }
    }
  }
  return out;
}

function extractUserToken(req) {
  const auth = typeof req.headers.authorization === 'string' ? req.headers.authorization : '';
  if (auth.startsWith('Bearer ')) {
    const bearer = auth.slice(7).trim();
    if (bearer) return { token: bearer, viaCookie: false };
  }
  const cookieVal = parseCookies(req)[USER_SESSION_COOKIE];
  if (cookieVal) return { token: cookieVal, viaCookie: true };
  return { token: null, viaCookie: false };
}

function setUserSessionCookie(res, token, maxAgeMs) {
  const maxAgeSec = Math.max(60, Math.floor(maxAgeMs / 1000));
  res.append(
    'Set-Cookie',
    USER_SESSION_COOKIE + '=' + encodeURIComponent(token) + '; Path=/; Max-Age=' + maxAgeSec + '; HttpOnly; Secure; SameSite=None; Partitioned'
  );
}

function clearUserSessionCookie(res) {
  res.append(
    'Set-Cookie',
    USER_SESSION_COOKIE + '=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=None; Partitioned'
  );
}

function checkAuthRateLimit(ip) {
  const now = Date.now();
  const windowMs = 5 * 60 * 1000;
  const maxAttempts = 25;
  const current = AUTH_ATTEMPTS_BY_IP.get(ip);
  if (!current || now > current.resetAt) {
    AUTH_ATTEMPTS_BY_IP.set(ip, { count: 1, resetAt: now + windowMs });
    return true;
  }
  if (current.count >= maxAttempts) return false;
  current.count += 1;
  return true;
}

function hasValidCsrfGuard(req) {
  if (req.headers['x-requested-with'] === 'TieAuth') return true;
  const origin = typeof req.headers.origin === 'string' ? req.headers.origin : '';
  const host = String(req.headers['x-forwarded-host'] || req.headers.host || '').split(',')[0].trim();
  if (!origin || !host) return false;
  try {
    return new URL(origin).host === host;
  } catch {
    return false;
  }
}

function createUserSession(usernameLower, rememberMe) {
  const ttlMs = rememberMe ? REMEMBER_SESSION_MS : SHORT_SESSION_MS;
  const now = Date.now();
  const token = crypto.randomBytes(32).toString('hex');
  const record = {
    tokenHash: sha256Hex(token),
    usernameLower,
    expiresAt: now + ttlMs,
    createdAt: now,
  };
  USER_SESSIONS.set(record.tokenHash, record);
  persistUserSessionToCloud(record);
  return { token, record, ttlMs };
}

function getAuthenticatedUser(req) {
  const { token, viaCookie } = extractUserToken(req);
  if (!token) return null;
  const tokenHash = sha256Hex(token);
  const session = USER_SESSIONS.get(tokenHash);
  if (!session) return null;
  if (Date.now() > session.expiresAt) {
    USER_SESSIONS.delete(tokenHash);
    deleteUserSessionFromCloud(tokenHash);
    return null;
  }
  const account = USER_ACCOUNTS.get(session.usernameLower);
  if (!account) {
    USER_SESSIONS.delete(tokenHash);
    deleteUserSessionFromCloud(tokenHash);
    return null;
  }
  return { account, session, viaCookie };
}

function toPublicUser(account) {
  return {
    username: account.username,
    createdAt: account.createdAt,
    lastLoginAt: account.lastLoginAt,
  };
}

const OWNER_VISITORS_HTML = [
  '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" />',
  '<meta name="viewport" content="width=device-width, initial-scale=1.0" />',
  '<title>Owner Visitor Log · Tie Chess Arena</title>',
  '<style>',
  '* { box-sizing: border-box; }',
  'body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: #090d14; color: #f1f5f9; padding: 24px 16px; }',
  '.wrap { max-width: 980px; margin: 0 auto; }',
  '.card { background: #111827; border: 1px solid rgba(255,255,255,0.1); border-radius: 14px; padding: 20px; }',
  'h1 { margin: 0 0 6px; font-size: 20px; }',
  '.muted { color: #94a3b8; font-size: 13px; }',
  '.row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 14px; }',
  'input { background: #0b111d; border: 1px solid rgba(255,255,255,0.14); border-radius: 8px; padding: 10px 12px; color: #fff; font-size: 14px; min-width: 240px; }',
  'button { background: #4f46e5; color: #fff; border: 0; border-radius: 8px; padding: 10px 16px; font-weight: 600; font-size: 13px; cursor: pointer; }',
  'button.ghost { background: #1e293b; border: 1px solid rgba(255,255,255,0.12); }',
  'table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px; }',
  'th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,0.08); vertical-align: top; }',
  'th { color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }',
  'code { font-family: ui-monospace, monospace; background: rgba(255,255,255,0.06); padding: 2px 6px; border-radius: 5px; color: #fcd34d; }',
  '.err { color: #fca5a5; margin-top: 10px; font-size: 13px; }',
  '.stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-top: 14px; }',
  '.stat-box { background: #0b111d; border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 12px 14px; }',
  '.stat-label { color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }',
  '.stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }',
  '.server-strip { background: #0b111d; border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 12px 14px; margin-top: 14px; }',
  '.pill-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }',
  '.srv-pill { background: rgba(79,70,229,0.16); border: 1px solid rgba(99,102,241,0.35); color: #e0e7ff; border-radius: 999px; padding: 4px 10px; font-size: 12px; }',
  '.hidden { display: none; }',
  '</style></head><body><div class="wrap">',
  '<div id="authCard" class="card">',
  '<h1 id="authTitle">Owner Visitor Dashboard</h1>',
  '<div id="authDesc" class="muted">Checking owner access configuration...</div>',
  '<form id="authForm" class="row">',
  '<input id="passInput" type="password" placeholder="Enter owner password..." required autocomplete="current-password" />',
  '<button id="authBtn" type="submit">Continue</button>',
  '</form><div id="authError" class="err hidden"></div></div>',
  '<div id="dashCard" class="card hidden">',
  '<div class="row" style="justify-content: space-between; margin-top: 0; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 14px;">',
  '<div><h1>Owner Admin Dashboard</h1><div id="summaryLine" class="muted">Loading...</div></div>',
  '<div class="row" style="margin-top: 0;">',
  '<button id="tabVisitorsBtn" type="button">Visitors &amp; IPs</button>',
  '<button id="tabServersBtn" type="button" class="ghost">🌐 Bot Servers</button>',
  '<button id="tabQuestionsBtn" type="button" class="ghost">📬 Questions</button>',
  '<button id="tabLbBtn" type="button" class="ghost">🏆 Edit Leaderboard</button>',
  '<button id="refreshBtn" type="button" class="ghost">Refresh</button>',
  '<button id="logoutBtn" type="button" class="ghost">Lock</button>',
  '</div></div>',
  '<div class="stats-grid">',
  '<div class="stat-box"><div class="stat-label">Bot Servers</div><div id="statServerCount" class="stat-val">0</div></div>',
  '<div class="stat-box"><div class="stat-label">Total Members</div><div id="statMemberCount" class="stat-val">0</div></div>',
  '<div class="stat-box"><div class="stat-label">Unique Visitors</div><div id="statVisitorCount" class="stat-val">0</div></div>',
  '<div class="stat-box"><div class="stat-label">Leaderboard Players</div><div id="statLbCount" class="stat-val">0</div></div>',
  '</div>',
  '<div id="visitorsPane">',
  '<div class="server-strip">',
  '<div class="muted" style="font-weight:600;color:#e2e8f0;">Connected Discord Servers <span id="inlineSrvCount" style="color:#fcd34d;">(0)</span></div>',
  '<div id="inlineSrvPills" class="pill-wrap"><span class="muted">Waiting for bot server sync...</span></div>',
  '</div>',
  '<div class="row" style="justify-content: space-between;">',
  '<input id="searchBox" type="text" placeholder="Filter by IP or player name..." style="min-width: 240px;" />',
  '</div>',
  '<div style="overflow-x: auto;"><table><thead><tr>',
  '<th>Player Name</th><th>IP Address</th><th>Visits</th><th>Last Seen</th><th>Device / Browser</th>',
  '</tr></thead><tbody id="visitorRows"></tbody></table></div></div>',
  '<div id="serversPane" class="hidden">',
  '<div class="row" style="justify-content: space-between;">',
  '<input id="srvSearchBox" type="text" placeholder="Filter by server name or ID..." style="min-width: 240px;" />',
  '<div id="srvSyncMeta" class="muted">Not synced yet</div>',
  '</div>',
  '<div style="overflow-x: auto;"><table><thead><tr>',
  '<th>#</th><th>Server Name</th><th>Server ID</th><th>Members</th><th>Bot Joined</th>',
  '</tr></thead><tbody id="serverRows"></tbody></table></div></div>',
  '<div id="questionsPane" class="hidden">',
  '<div class="row" style="justify-content: space-between;">',
  '<div class="muted">Website questions forwarded via Tie Bot DM to <strong style="color:#fcd34d;">@no0b_legend</strong> &amp; <strong style="color:#fcd34d;">@cr.__.1410_41382</strong></div>',
  '<div id="qMeta" class="muted">0 total</div>',
  '</div>',
  '<div style="overflow-x: auto;"><table><thead><tr>',
  '<th>From</th><th>Question / Message</th><th>DM Status</th><th>Received</th>',
  '</tr></thead><tbody id="questionRows"></tbody></table></div></div>',
  '<div id="leaderboardPane" class="hidden">',
  '<form id="lbAddForm" class="row" style="background:#0b111d;padding:12px;border-radius:10px;border:1px solid rgba(255,255,255,0.08);">',
  '<input id="lbNewName" type="text" placeholder="Player name" maxlength="40" required style="min-width:150px;flex:1;" />',
  '<input id="lbNewWins" type="number" min="0" value="0" placeholder="Wins" style="min-width:74px;width:84px;" />',
  '<input id="lbNewLosses" type="number" min="0" value="0" placeholder="Losses" style="min-width:74px;width:84px;" />',
  '<input id="lbNewDraws" type="number" min="0" value="0" placeholder="Draws" style="min-width:74px;width:84px;" />',
  '<input id="lbNewPoints" type="number" min="0" placeholder="Pts (auto)" style="min-width:95px;width:108px;" />',
  '<button type="submit">Add / Update Player</button>',
  '<button id="lbResetBtn" type="button" class="ghost" style="color:#fda4af;border-color:rgba(244,63,94,0.35);">Reset All</button>',
  '</form><div id="lbMsg" class="muted" style="margin-top:8px;"></div>',
  '<div style="overflow-x: auto;"><table><thead><tr>',
  '<th>#</th><th>Player Name</th><th>Wins</th><th>Losses</th><th>Draws</th><th>Points</th><th>Actions</th>',
  '</tr></thead><tbody id="lbRows"></tbody></table></div></div></div></div>',
  '<script>',
  'let ownerToken = null; let mode = "login"; let activeTab = "visitors"; let cachedVisitors = []; let cachedLeaderboard = []; let cachedQuestions = []; let cachedServersState = { serverCount: 0, totalMembers: 0, updatedAt: 0, servers: [] }; let resetArmed = false;',
  'function switchTab(next) {',
  '  activeTab = next;',
  '  document.getElementById("visitorsPane").classList.toggle("hidden", next !== "visitors");',
  '  document.getElementById("serversPane").classList.toggle("hidden", next !== "servers");',
  '  document.getElementById("questionsPane").classList.toggle("hidden", next !== "questions");',
  '  document.getElementById("leaderboardPane").classList.toggle("hidden", next !== "leaderboard");',
  '  document.getElementById("tabVisitorsBtn").className = next === "visitors" ? "" : "ghost";',
  '  document.getElementById("tabServersBtn").className = next === "servers" ? "" : "ghost";',
  '  document.getElementById("tabQuestionsBtn").className = next === "questions" ? "" : "ghost";',
  '  document.getElementById("tabLbBtn").className = next === "leaderboard" ? "" : "ghost";',
  '  if (next === "leaderboard") loadLeaderboardAdmin(); else if (next === "servers") loadServersAdmin(); else if (next === "questions") loadQuestionsAdmin(); else renderRows();',
  '}',
  'function renderQuestionsAdmin() {',
  '  const pending = cachedQuestions.filter((q) => !q.deliveredAt).length;',
  '  document.getElementById("tabQuestionsBtn").textContent = "📬 Questions (" + cachedQuestions.length + ")";',
  '  document.getElementById("qMeta").textContent = cachedQuestions.length + " total · " + pending + " pending DM";',
  '  const tbody = document.getElementById("questionRows"); tbody.textContent = "";',
  '  if (!cachedQuestions.length) {',
  '    const tr = document.createElement("tr"); const td = document.createElement("td");',
  '    td.colSpan = 4; td.className = "muted"; td.textContent = "No questions submitted yet.";',
  '    tr.appendChild(td); tbody.appendChild(tr); return;',
  '  }',
  '  for (const q of cachedQuestions) {',
  '    const tr = document.createElement("tr");',
  '    const tdSender = document.createElement("td"); tdSender.style.fontWeight = "600"; tdSender.textContent = q.sender || "Anonymous Visitor";',
  '    const tdMsg = document.createElement("td"); tdMsg.style.whiteSpace = "pre-wrap"; tdMsg.style.maxWidth = "420px"; tdMsg.textContent = q.message || "";',
  '    const tdStatus = document.createElement("td");',
  '    if (q.deliveredAt) { const toList = Array.isArray(q.deliveredTo) && q.deliveredTo.length ? q.deliveredTo.join(", ") : "owners"; tdStatus.style.color = "#6ee7b7"; tdStatus.textContent = "Sent to " + toList; } else { tdStatus.style.color = "#fcd34d"; tdStatus.textContent = "Pending bot DM"; }',
  '    const tdTime = document.createElement("td"); tdTime.className = "muted"; tdTime.textContent = q.createdAt ? new Date(q.createdAt).toLocaleString() : "-";',
  '    tr.append(tdSender, tdMsg, tdStatus, tdTime); tbody.appendChild(tr);',
  '  }',
  '}',
  'function renderServersAdmin() {',
  '  const list = Array.isArray(cachedServersState.servers) ? cachedServersState.servers : [];',
  '  const count = Number(cachedServersState.serverCount || list.length || 0);',
  '  const members = Number(cachedServersState.totalMembers || 0);',
  '  document.getElementById("statServerCount").textContent = String(count);',
  '  document.getElementById("statMemberCount").textContent = members.toLocaleString();',
  '  document.getElementById("inlineSrvCount").textContent = "(" + count + ")";',
  '  document.getElementById("tabServersBtn").textContent = "🌐 Bot Servers (" + count + ")";',
  '  const syncMeta = document.getElementById("srvSyncMeta");',
  '  syncMeta.textContent = cachedServersState.updatedAt ? ("Last synced: " + new Date(cachedServersState.updatedAt).toLocaleString()) : "Waiting for first bot sync...";',
  '  const pills = document.getElementById("inlineSrvPills"); pills.textContent = "";',
  '  if (!list.length) {',
  '    const span = document.createElement("span"); span.className = "muted";',
  '    span.textContent = count > 0 ? (count + " server(s) connected — update bot.py on KataBump to sync names.") : "No bot server sync received yet. Restart bot.py after deploying.";',
  '    pills.appendChild(span);',
  '  } else {',
  '    for (const s of list.slice(0, 40)) {',
  '      const pill = document.createElement("span"); pill.className = "srv-pill";',
  '      pill.textContent = s.name + " (" + Number(s.memberCount || 0).toLocaleString() + ")";',
  '      pills.appendChild(pill);',
  '    }',
  '    if (list.length > 40) {',
  '      const more = document.createElement("span"); more.className = "muted";',
  '      more.textContent = "+" + (list.length - 40) + " more — open Bot Servers tab";',
  '      pills.appendChild(more);',
  '    }',
  '  }',
  '  const q = (document.getElementById("srvSearchBox").value || "").trim().toLowerCase();',
  '  const filtered = list.filter((s) => !q || (s.name || "").toLowerCase().includes(q) || (s.id || "").toLowerCase().includes(q));',
  '  const tbody = document.getElementById("serverRows"); tbody.textContent = "";',
  '  if (!filtered.length) {',
  '    const tr = document.createElement("tr"); const td = document.createElement("td");',
  '    td.colSpan = 5; td.className = "muted";',
  '    td.textContent = list.length ? "No servers match your filter." : "No bot servers synced yet. Update and restart bot.py on KataBump.";',
  '    tr.appendChild(td); tbody.appendChild(tr); return;',
  '  }',
  '  filtered.forEach((s, idx) => {',
  '    const tr = document.createElement("tr");',
  '    const tdIdx = document.createElement("td"); tdIdx.textContent = String(idx + 1);',
  '    const tdName = document.createElement("td"); tdName.style.fontWeight = "600"; tdName.textContent = s.name || "Unnamed Server";',
  '    const tdId = document.createElement("td"); const code = document.createElement("code"); code.textContent = s.id || "-"; tdId.appendChild(code);',
  '    const tdMem = document.createElement("td"); tdMem.textContent = Number(s.memberCount || 0).toLocaleString();',
  '    const tdJoin = document.createElement("td"); tdJoin.className = "muted"; tdJoin.textContent = s.joinedAt ? new Date(s.joinedAt).toLocaleDateString() : "-";',
  '    tr.append(tdIdx, tdName, tdId, tdMem, tdJoin); tbody.appendChild(tr);',
  '  });',
  '}',
  'function renderRows() {',
  '  const q = (document.getElementById("searchBox").value || "").trim().toLowerCase();',
  '  const tbody = document.getElementById("visitorRows"); tbody.textContent = "";',
  '  const filtered = cachedVisitors.filter((v) => !q || (v.ip || "").toLowerCase().includes(q) || (v.name || "").toLowerCase().includes(q));',
  '  const srvCount = Number(cachedServersState.serverCount || (cachedServersState.servers || []).length || 0);',
  '  document.getElementById("statVisitorCount").textContent = String(cachedVisitors.length);',
  '  document.getElementById("statLbCount").textContent = String(cachedLeaderboard.length);',
  '  const storageLabel = window.__tieStorageMode === "postgres" ? "Permanent Cloud DB (PostgreSQL — tie_bot_servers, tie_leaderboard & tie_visitors)" : window.__tieStorageMode === "upstash" ? "Permanent Cloud DB (Upstash)" : "Temporary Disk (Add DATABASE_URL in Render to save forever)";',
  '  document.getElementById("summaryLine").textContent = "Bot Servers: " + srvCount + " · Unique IPs: " + cachedVisitors.length + " · Leaderboard Players: " + cachedLeaderboard.length + " · Storage: " + storageLabel;',
  '  if (!filtered.length) {',
  '    const tr = document.createElement("tr"); const td = document.createElement("td");',
  '    td.colSpan = 5; td.className = "muted"; td.textContent = "No visitors recorded yet.";',
  '    tr.appendChild(td); tbody.appendChild(tr); return;',
  '  }',
  '  for (const v of filtered) {',
  '    const tr = document.createElement("tr");',
  '    const tdName = document.createElement("td"); tdName.textContent = v.name || "Guest (no name saved yet)";',
  '    const tdIp = document.createElement("td"); const code = document.createElement("code"); code.textContent = v.ip; tdIp.appendChild(code);',
  '    const tdVisits = document.createElement("td"); tdVisits.textContent = String(v.visits || 1);',
  '    const tdLast = document.createElement("td"); tdLast.textContent = new Date(v.lastSeenAt).toLocaleString();',
  '    const tdUa = document.createElement("td"); tdUa.className = "muted"; tdUa.textContent = v.userAgent || "-";',
  '    tr.append(tdName, tdIp, tdVisits, tdLast, tdUa); tbody.appendChild(tr);',
  '  }',
  '}',
  'function renderLeaderboardAdmin() {',
  '  const tbody = document.getElementById("lbRows"); tbody.textContent = "";',
  '  if (!cachedLeaderboard.length) {',
  '    const tr = document.createElement("tr"); const td = document.createElement("td");',
  '    td.colSpan = 7; td.className = "muted"; td.textContent = "No leaderboard players yet. Add a player above or finish a chess match.";',
  '    tr.appendChild(td); tbody.appendChild(tr); return;',
  '  }',
  '  for (const p of cachedLeaderboard) {',
  '    const tr = document.createElement("tr");',
  '    const tdRank = document.createElement("td"); tdRank.textContent = "#" + p.rank;',
  '    const mkInput = (type, val, w) => { const inp = document.createElement("input"); inp.type = type; inp.value = String(val); inp.style.minWidth = w + "px"; inp.style.width = w + "px"; inp.style.padding = "6px 8px"; inp.style.fontSize = "13px"; return inp; };',
  '    const tdName = document.createElement("td"); const nameInp = mkInput("text", p.name, 145); tdName.appendChild(nameInp);',
  '    const tdW = document.createElement("td"); const wInp = mkInput("number", p.wins, 64); wInp.min = "0"; tdW.appendChild(wInp);',
  '    const tdL = document.createElement("td"); const lInp = mkInput("number", p.losses, 64); lInp.min = "0"; tdL.appendChild(lInp);',
  '    const tdD = document.createElement("td"); const dInp = mkInput("number", p.draws, 64); dInp.min = "0"; tdD.appendChild(dInp);',
  '    const tdP = document.createElement("td"); const pInp = mkInput("number", p.points, 76); pInp.min = "0"; tdP.appendChild(pInp);',
  '    const tdAct = document.createElement("td"); tdAct.style.display = "flex"; tdAct.style.gap = "6px";',
  '    const saveBtn = document.createElement("button"); saveBtn.type = "button"; saveBtn.textContent = "Save"; saveBtn.style.padding = "6px 10px"; saveBtn.style.fontSize = "12px";',
  '    saveBtn.onclick = async () => { saveBtn.disabled = true; await saveLeaderboardRow({ playerKey: p.playerKey, name: nameInp.value.trim(), discordId: p.discordId || null, wins: Number(wInp.value) || 0, losses: Number(lInp.value) || 0, draws: Number(dInp.value) || 0, points: Number(pInp.value) || 0 }); saveBtn.disabled = false; };',
  '    const delBtn = document.createElement("button"); delBtn.type = "button"; delBtn.className = "ghost"; delBtn.textContent = "Delete"; delBtn.style.padding = "6px 10px"; delBtn.style.fontSize = "12px"; delBtn.style.color = "#fda4af";',
  '    delBtn.onclick = async () => { delBtn.disabled = true; await deleteLeaderboardRow(p.playerKey); delBtn.disabled = false; };',
  '    tdAct.append(saveBtn, delBtn); tr.append(tdRank, tdName, tdW, tdL, tdD, tdP, tdAct); tbody.appendChild(tr);',
  '  }',
  '}',
  'async function loadLeaderboardAdmin() {',
  '  if (!ownerToken) return;',
  '  const res = await fetch("/api/admin/leaderboard", { headers: { Authorization: "Bearer " + ownerToken }, cache: "no-store" });',
  '  if (res.status === 401) return;',
  '  const data = await res.json(); cachedLeaderboard = Array.isArray(data.players) ? data.players : []; window.__tieStorageMode = data.storageMode || window.__tieStorageMode || "disk"; renderRows(); renderLeaderboardAdmin();',
  '}',
  'async function saveLeaderboardRow(payload) {',
  '  const msgEl = document.getElementById("lbMsg"); msgEl.textContent = "";',
  '  const res = await fetch("/api/admin/leaderboard/upsert", { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer " + ownerToken }, body: JSON.stringify(payload) });',
  '  const data = await res.json().catch(() => ({}));',
  '  if (!res.ok) { msgEl.textContent = data.detail || "Could not update player."; return; }',
  '  cachedLeaderboard = Array.isArray(data.players) ? data.players : []; renderRows(); renderLeaderboardAdmin(); msgEl.textContent = "Saved leaderboard changes!";',
  '}',
  'async function deleteLeaderboardRow(playerKey) {',
  '  const msgEl = document.getElementById("lbMsg"); msgEl.textContent = "";',
  '  const res = await fetch("/api/admin/leaderboard/" + encodeURIComponent(playerKey), { method: "DELETE", headers: { Authorization: "Bearer " + ownerToken } });',
  '  const data = await res.json().catch(() => ({}));',
  '  if (!res.ok) { msgEl.textContent = data.detail || "Could not delete player."; return; }',
  '  cachedLeaderboard = Array.isArray(data.players) ? data.players : []; renderRows(); renderLeaderboardAdmin(); msgEl.textContent = "Player removed from leaderboard.";',
  '}',
  'async function loadServersAdmin() {',
  '  if (!ownerToken) return;',
  '  const res = await fetch("/api/admin/servers", { headers: { Authorization: "Bearer " + ownerToken }, cache: "no-store" });',
  '  if (res.status === 401) return;',
  '  const data = await res.json(); cachedServersState = data; window.__tieStorageMode = data.storageMode || window.__tieStorageMode || "disk"; renderServersAdmin(); renderRows();',
  '}',
  'async function loadQuestionsAdmin() {',
  '  if (!ownerToken) return;',
  '  const res = await fetch("/api/admin/questions", { headers: { Authorization: "Bearer " + ownerToken }, cache: "no-store" });',
  '  if (res.status === 401) return;',
  '  const data = await res.json(); cachedQuestions = Array.isArray(data.questions) ? data.questions : []; renderQuestionsAdmin();',
  '}',
  'async function loadVisitors() {',
  '  if (!ownerToken) return;',
  '  const res = await fetch("/api/admin/visitors", { headers: { Authorization: "Bearer " + ownerToken }, cache: "no-store" });',
  '  if (res.status === 401) { ownerToken = null; document.getElementById("dashCard").classList.add("hidden"); document.getElementById("authCard").classList.remove("hidden"); return; }',
  '  const data = await res.json(); cachedVisitors = Array.isArray(data.visitors) ? data.visitors : []; window.__tieStorageMode = data.storageMode || "disk"; await Promise.all([loadServersAdmin(), loadQuestionsAdmin(), loadLeaderboardAdmin()]);',
  '}',
  'async function init() {',
  '  const res = await fetch("/api/admin/status", { cache: "no-store" }); const status = await res.json();',
  '  const title = document.getElementById("authTitle"); const desc = document.getElementById("authDesc");',
  '  const btn = document.getElementById("authBtn"); const input = document.getElementById("passInput"); const form = document.getElementById("authForm");',
  '  if (status.requiresEnvSetup) {',
  '    form.classList.add("hidden"); title.textContent = "Owner Lock Active — Add ADMIN_KEY in Render";',
  '    desc.textContent = "For security, only the site owner can unlock this page. Go to Render Dashboard -> Environment -> Add Environment Variable: ADMIN_KEY = your-secret-password, save & wait for redeploy, then refresh.";',
  '    return;',
  '  }',
  '  form.classList.remove("hidden");',
  '  if (!status.configuredViaEnv && !status.claimed) {',
  '    mode = "claim"; title.textContent = "Set Owner Password (First-Time Setup)";',
  '    desc.textContent = "Choose a private password to lock your Visitor & IP Dashboard. Only you will have access.";',
  '    input.placeholder = "Create owner password (min 6 chars)..."; btn.textContent = "Set Password & Open";',
  '  } else {',
  '    mode = "login"; title.textContent = "Owner Login Required";',
  '    desc.textContent = status.configuredViaEnv ? "Enter your ADMIN_KEY password to view website visitors and manage the leaderboard." : "Enter your owner password to view website visitors and manage the leaderboard.";',
  '    btn.textContent = "Unlock Dashboard";',
  '  }',
  '}',
  'document.getElementById("authForm").addEventListener("submit", async (e) => {',
  '  e.preventDefault(); const errEl = document.getElementById("authError"); errEl.classList.add("hidden");',
  '  const password = document.getElementById("passInput").value;',
  '  const endpoint = mode === "claim" ? "/api/admin/claim" : "/api/admin/login";',
  '  const res = await fetch(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password }) });',
  '  const data = await res.json().catch(() => ({}));',
  '  if (!res.ok || !data.token) { errEl.textContent = data.detail || "Invalid password."; errEl.classList.remove("hidden"); return; }',
  '  ownerToken = data.token; document.getElementById("passInput").value = "";',
  '  document.getElementById("authCard").classList.add("hidden"); document.getElementById("dashCard").classList.remove("hidden");',
  '  await loadVisitors();',
  '});',
  'document.getElementById("lbAddForm").addEventListener("submit", async (e) => {',
  '  e.preventDefault(); const name = document.getElementById("lbNewName").value.trim(); if (!name) return;',
  '  const wins = Number(document.getElementById("lbNewWins").value) || 0;',
  '  const losses = Number(document.getElementById("lbNewLosses").value) || 0;',
  '  const draws = Number(document.getElementById("lbNewDraws").value) || 0;',
  '  const ptsRaw = document.getElementById("lbNewPoints").value.trim();',
  '  const points = ptsRaw === "" ? (wins * 3 + draws) : (Number(ptsRaw) || 0);',
  '  await saveLeaderboardRow({ name, wins, losses, draws, points });',
  '  document.getElementById("lbNewName").value = ""; document.getElementById("lbNewWins").value = "0"; document.getElementById("lbNewLosses").value = "0"; document.getElementById("lbNewDraws").value = "0"; document.getElementById("lbNewPoints").value = "";',
  '});',
  'document.getElementById("lbResetBtn").addEventListener("click", async () => {',
  '  const btn = document.getElementById("lbResetBtn");',
  '  if (!resetArmed) { resetArmed = true; btn.textContent = "Click again to confirm Reset"; setTimeout(() => { resetArmed = false; btn.textContent = "Reset All"; }, 4000); return; }',
  '  resetArmed = false; btn.textContent = "Reset All";',
  '  const res = await fetch("/api/admin/leaderboard/reset", { method: "POST", headers: { Authorization: "Bearer " + ownerToken } });',
  '  if (res.ok) { cachedLeaderboard = []; renderRows(); renderLeaderboardAdmin(); document.getElementById("lbMsg").textContent = "Leaderboard cleared."; }',
  '});',
  'document.getElementById("tabVisitorsBtn").addEventListener("click", () => switchTab("visitors"));',
  'document.getElementById("tabServersBtn").addEventListener("click", () => switchTab("servers"));',
  'document.getElementById("tabQuestionsBtn").addEventListener("click", () => switchTab("questions"));',
  'document.getElementById("tabLbBtn").addEventListener("click", () => switchTab("leaderboard"));',
  'document.getElementById("searchBox").addEventListener("input", renderRows);',
  'document.getElementById("srvSearchBox").addEventListener("input", renderServersAdmin);',
  'document.getElementById("refreshBtn").addEventListener("click", () => activeTab === "leaderboard" ? loadLeaderboardAdmin() : (activeTab === "servers" ? loadServersAdmin() : (activeTab === "questions" ? loadQuestionsAdmin() : loadVisitors())));',
  'document.getElementById("logoutBtn").addEventListener("click", () => { ownerToken = null; document.getElementById("dashCard").classList.add("hidden"); document.getElementById("authCard").classList.remove("hidden"); init(); });',
  'init();',
  '</script></body></html>'
].join('');

const PIECE_VALUES = { p: 100, n: 320, b: 330, r: 500, q: 900, k: 0 };
const CENTER_SQUARES = new Set(['d4', 'd5', 'e4', 'e5']);

function pickSmartAiMove(chess) {
  const moves = chess.moves({ verbose: true });
  if (!moves.length) return null;

  let bestScore = -Infinity;
  let bestMove = moves[0];

  for (const move of moves) {
    let score = Math.random() * 12;
    if (move.captured) score += PIECE_VALUES[move.captured] ?? 100;
    if (CENTER_SQUARES.has(move.to)) score += 25;
    if (move.promotion) score += 800;

    chess.move(move);
    if (chess.isCheckmate()) score += 100000;
    else if (chess.isCheck()) score += 45;
    chess.undo();

    if (score > bestScore) {
      bestScore = score;
      bestMove = move;
    }
  }
  return bestMove;
}

function recomputeStatus(room, chess) {
  const whiteName = room.white.name;
  const blackName = room.black.name;

  if (room.resignedColor) {
    const loser = room.resignedColor === 'White' ? whiteName : blackName;
    const winner = room.resignedColor === 'White' ? blackName : whiteName;
    room.finished = true;
    room.winnerName = winner;
    room.endReason = `${loser} resigned`;
    room.statusText = `${loser} resigned! Winner: ${winner}`;
    return;
  }

  if (chess.isCheckmate()) {
    const winnerColor = chess.turn() === 'w' ? 'Black' : 'White';
    const winner = winnerColor === 'White' ? whiteName : blackName;
    room.finished = true;
    room.winnerName = winner;
    room.endReason = 'Checkmate';
    room.statusText = `Checkmate! Winner: ${winner} (${winnerColor})`;
    return;
  }

  if (chess.isStalemate() || chess.isDraw() || chess.isInsufficientMaterial() || chess.isThreefoldRepetition()) {
    const reason = chess.isStalemate() ? 'Stalemate' : 'Draw';
    room.finished = true;
    room.winnerName = null;
    room.endReason = reason;
    room.statusText = `Draw (${reason}) — ${whiteName} vs ${blackName}`;
    return;
  }

  const turnColor = chess.turn() === 'w' ? 'White' : 'Black';
  const turnName = turnColor === 'White' ? whiteName : blackName;
  room.turn = turnColor;
  room.finished = false;
  room.winnerName = null;
  room.endReason = null;
  room.statusText = `${turnName}'s turn (${turnColor})${chess.isCheck() ? ' · CHECK!' : ''}`;
}

function isRoomPlayerToken(room, token) {
  if (!token) return null;
  if (token === room.white.token) return 'w';
  if (room.black.token && token === room.black.token) return 'b';
  return null;
}

function toPublicView(room, token = null, clientKey = null) {
  let viewerRole = 'spectator';
  if (token) {
    if (token === room.white.token) {
      const takenByOther = room.white.joined && Boolean(room.white.claimedBy) && Boolean(clientKey) && room.white.claimedBy !== clientKey;
      viewerRole = takenByOther ? 'spectator' : 'w';
    } else if (room.black.token && token === room.black.token) {
      const takenByOther = room.black.joined && Boolean(room.black.claimedBy) && Boolean(clientKey) && room.black.claimedBy !== clientKey;
      viewerRole = takenByOther ? 'spectator' : 'b';
    }
  }

  const needsJoin = (viewerRole === 'w' && !room.white.joined) || (viewerRole === 'b' && !room.black.joined);

  return {
    gameId: room.gameId,
    mode: room.mode,
    source: room.source,
    fen: room.fen,
    turn: room.turn,
    history: room.history,
    lastMove: room.lastMove,
    lastMoveNote: room.lastMoveNote,
    finished: room.finished,
    winnerName: room.winnerName,
    endReason: room.endReason,
    statusText: room.statusText,
    whiteName: room.white.name,
    blackName: room.black.name,
    whiteJoined: room.white.joined,
    blackJoined: room.black.joined,
    needsJoin,
    whiteId: room.white.id,
    blackId: room.black.id,
    version: room.version,
    chatVersion: room.chatVersion,
    viewerRole,
  };
}

function broadcastRoom(room, extraPayload) {
  const clients = ROOM_CLIENTS.get(room.gameId);
  if (!clients || clients.size === 0) return;

  const payload = JSON.stringify(extraPayload || { type: 'state', game: toPublicView(room) });
  for (const res of clients) {
    try {
      res.write(`data: ${payload}\n\n`);
    } catch {
      clients.delete(res);
    }
  }
}

function broadcastPublicChat() {
  if (PUBLIC_CHAT_CLIENTS.size === 0) return;
  const payload = JSON.stringify({
    type: 'public_chat',
    messages: PUBLIC_CHAT,
    lastMessageAt: lastPublicChatAt,
    idleResetMs: PUBLIC_CHAT_IDLE_MS,
  });
  for (const res of PUBLIC_CHAT_CLIENTS) {
    try {
      res.write(`data: ${payload}\n\n`);
    } catch {
      PUBLIC_CHAT_CLIENTS.delete(res);
    }
  }
}

function prunePublicChatIfIdle() {
  if (PUBLIC_CHAT.length > 0 && lastPublicChatAt > 0 && Date.now() - lastPublicChatAt >= PUBLIC_CHAT_IDLE_MS) {
    PUBLIC_CHAT = [];
    lastPublicChatAt = 0;
    broadcastPublicChat();
  }
}

const AI_DISCONNECT_GRACE_MS = 4 * 1000;
const AI_INITIAL_CONNECT_GRACE_MS = 10 * 1000;
const PVP_REJOIN_GRACE_MS = 5 * 60 * 1000;
const PVP_NO_MOVE_IDLE_MS = 10 * 60 * 1000;
const DISCORD_UNOPENED_IDLE_MS = 10 * 60 * 1000;

function scheduleCleanupSoon(delayMs) {
  setTimeout(cleanupOldRooms, delayMs).unref();
}

function isSeatGone(seat, now, graceMs) {
  if (!seat.joined) return true;
  if (seat.left) return true;
  if (seat.connections > 0) return false;
  return now - seat.lastActiveAt >= graceMs;
}

function isRoomAbandoned(room, now) {
  if (room.finished) return false;
  if (room.mode === 'ai') {
    if (room.white.left) return true;
    if (room.source === 'discord' && !room.anyConnected) {
      return now - (room.createdAt || room.updatedAt) >= DISCORD_UNOPENED_IDLE_MS;
    }
    const aiGrace = room.white.everConnected ? AI_DISCONNECT_GRACE_MS : AI_INITIAL_CONNECT_GRACE_MS;
    return isSeatGone(room.white, now, aiGrace);
  }
  const lastMoveRef = room.lastMoveAt || room.createdAt || room.updatedAt;
  if (now - lastMoveRef >= PVP_NO_MOVE_IDLE_MS) return true;
  if (room.source === 'discord' && !room.anyConnected) {
    if (room.white.left && room.black.left) return true;
    return now - lastMoveRef >= DISCORD_UNOPENED_IDLE_MS;
  }
  const whiteGone = isSeatGone(room.white, now, PVP_REJOIN_GRACE_MS);
  const blackGone = isSeatGone(room.black, now, PVP_REJOIN_GRACE_MS);
  return whiteGone && blackGone;
}

function deleteRoom(id) {
  GAMES.delete(id);
  const clients = ROOM_CLIENTS.get(id);
  if (clients) {
    for (const clientRes of clients) {
      try { clientRes.end(); } catch {}
    }
    ROOM_CLIENTS.delete(id);
  }
}

function cleanupOldRooms() {
  const now = Date.now();
  const maxAgeMs = 12 * 60 * 60 * 1000;
  const finishedGraceMs = 15 * 60 * 1000;
  for (const [id, room] of GAMES.entries()) {
    if (room.white.connections > 0 && !room.white.left) room.white.lastActiveAt = now;
    if (room.black.connections > 0 && !room.black.left) room.black.lastActiveAt = now;
    if (
      now - room.updatedAt > maxAgeMs ||
      (room.finished && now - room.updatedAt > finishedGraceMs) ||
      isRoomAbandoned(room, now)
    ) {
      deleteRoom(id);
    }
  }
}

setInterval(cleanupOldRooms, 5 * 1000).unref();
setInterval(prunePublicChatIfIdle, 60 * 1000).unref();

app.use((req, _res, next) => {
  if (req.method === 'GET' && (req.path === '/' || req.path === '/index.html')) {
    recordVisitor(req, null, req.originalUrl);
  }
  next();
});

app.get('/owner-visitors', (_req, res) => {
  res.type('html').send(OWNER_VISITORS_HTML);
});

app.get('/api/admin/status', (_req, res) => {
  const configuredViaEnv = Boolean(typeof process.env.ADMIN_KEY === 'string' && process.env.ADMIN_KEY.trim());
  const requiresEnvSetup = Boolean(process.env.RENDER) && !configuredViaEnv;
  res.json({ configuredViaEnv, claimed: Boolean(claimedOwnerAuth), requiresEnvSetup });
});

app.post('/api/admin/claim', (req, res) => {
  const configuredViaEnv = Boolean(typeof process.env.ADMIN_KEY === 'string' && process.env.ADMIN_KEY.trim());
  if (process.env.RENDER && !configuredViaEnv) {
    return res.status(403).json({ detail: 'Set ADMIN_KEY in Render Environment Variables to unlock owner access.' });
  }
  if (configuredViaEnv || claimedOwnerAuth) {
    return res.status(403).json({ detail: 'Owner password is already set. Please log in.' });
  }
  const password = typeof req.body?.password === 'string' ? req.body.password.trim() : '';
  if (password.length < 6) {
    return res.status(400).json({ detail: 'Password must be at least 6 characters.' });
  }
  const record = hashOwnerPassword(password);
  claimedOwnerAuth = record;
  saveOwnerAuthToDisk(record);
  res.json({ token: createOwnerSession() });
});

app.post('/api/admin/login', (req, res) => {
  const password = typeof req.body?.password === 'string' ? req.body.password : '';
  if (!password || !verifyOwnerPassword(password)) {
    return res.status(401).json({ detail: 'Incorrect owner password.' });
  }
  res.json({ token: createOwnerSession() });
});

app.get('/api/admin/visitors', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  const visitors = Array.from(VISITORS.values()).sort((a, b) => b.lastSeenAt - a.lastSeenAt);
  res.json({
    totalVisitors: visitors.length,
    serverCount: BOT_SERVERS_STATE.serverCount,
    totalMembers: BOT_SERVERS_STATE.totalMembers,
    storageMode,
    visitors,
  });
});

app.get('/api/admin/servers', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  res.json({
    serverCount: BOT_SERVERS_STATE.serverCount,
    totalMembers: BOT_SERVERS_STATE.totalMembers,
    updatedAt: BOT_SERVERS_STATE.updatedAt,
    storageMode,
    servers: BOT_SERVERS_STATE.servers,
  });
});

app.get('/api/bot/stats', (_req, res) => {
  res.json({
    serverCount: BOT_SERVERS_STATE.serverCount,
    totalMembers: BOT_SERVERS_STATE.totalMembers,
    updatedAt: BOT_SERVERS_STATE.updatedAt,
  });
});

let lastBotServerSyncAt = 0;
app.post('/api/bot/servers', (req, res) => {
  if (!hasValidBotSyncKey(req)) {
    return res.status(401).json({ detail: 'Invalid BOT_SYNC_KEY.' });
  }
  const now = Date.now();
  if (now - lastBotServerSyncAt < 3000) {
    return res.status(429).json({ detail: 'Sync throttled. Try again in a few seconds.' });
  }
  const body = req.body ?? {};
  if (!Array.isArray(body.servers) && typeof body.serverCount !== 'number') {
    return res.status(400).json({ detail: 'Invalid bot server payload.' });
  }
  BOT_SERVERS_STATE = normalizeBotServersSnapshot({ ...body, updatedAt: now });
  lastBotServerSyncAt = now;
  saveBotServersToDisk();
  persistBotServersToCloud(BOT_SERVERS_STATE);
  res.json({ ok: true, serverCount: BOT_SERVERS_STATE.serverCount, totalMembers: BOT_SERVERS_STATE.totalMembers, updatedAt: BOT_SERVERS_STATE.updatedAt });
});

app.post('/api/ask-question', (req, res) => {
  const ip = getClientIp(req);
  const now = Date.now();
  const lastSent = QUESTION_LAST_SENT_BY_IP.get(ip) || 0;
  if (now - lastSent < 20000) {
    const waitSec = Math.ceil((20000 - (now - lastSent)) / 1000);
    return res.status(429).json({ detail: 'Please wait ' + waitSec + 's before sending another question.' });
  }
  const cleanSenderRaw = typeof req.body?.sender === 'string' ? req.body.sender.replace(/[\u0000-\u001f\u007f]/g, ' ').trim() : '';
  const cleanMsgRaw = typeof req.body?.message === 'string' ? req.body.message.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, '').trim() : '';
  if (cleanMsgRaw.length < 3) {
    return res.status(400).json({ detail: 'Please write at least a short question (3+ characters).' });
  }
  const entry = {
    id: crypto.randomBytes(8).toString('hex'),
    sender: cleanSenderRaw ? cleanSenderRaw.slice(0, 80) : 'Anonymous Visitor',
    message: cleanMsgRaw.slice(0, 1000),
    ip,
    createdAt: now,
    deliveredAt: null,
    deliveredTo: [],
  };
  QUESTION_LAST_SENT_BY_IP.set(ip, now);
  ASK_QUESTIONS.push(entry);
  if (ASK_QUESTIONS.length > 200) ASK_QUESTIONS = ASK_QUESTIONS.slice(-200);
  saveQuestionsToDisk();
  persistQuestionToCloud(entry);
  res.json({ ok: true, id: entry.id });
});

app.get('/api/bot/questions/pending', (req, res) => {
  if (!hasValidBotSyncKey(req)) {
    return res.status(401).json({ detail: 'Invalid BOT_SYNC_KEY.' });
  }
  const pending = ASK_QUESTIONS.filter((q) => !q.deliveredAt)
    .slice(0, 20)
    .map((q) => ({ id: q.id, sender: q.sender, message: q.message, createdAt: q.createdAt }));
  res.json({ questions: pending });
});

app.post('/api/bot/questions/ack', (req, res) => {
  if (!hasValidBotSyncKey(req)) {
    return res.status(401).json({ detail: 'Invalid BOT_SYNC_KEY.' });
  }
  const now = Date.now();
  const resultsList = Array.isArray(req.body?.results) ? req.body.results : null;
  const idsList = Array.isArray(req.body?.ids) ? req.body.ids : [];
  const defaultTo = Array.isArray(req.body?.deliveredTo)
    ? req.body.deliveredTo.map((x) => String(x).slice(0, 64)).slice(0, 10)
    : [];
  let ackedCount = 0;
  if (resultsList) {
    for (const r of resultsList) {
      if (!r || typeof r.id !== 'string') continue;
      const found = ASK_QUESTIONS.find((q) => q.id === r.id);
      if (!found) continue;
      found.deliveredAt = now;
      found.deliveredTo = Array.isArray(r.deliveredTo)
        ? r.deliveredTo.map((x) => String(x).slice(0, 64)).slice(0, 10)
        : defaultTo;
      persistQuestionToCloud(found);
      ackedCount += 1;
    }
  } else {
    for (const rawId of idsList) {
      const found = ASK_QUESTIONS.find((q) => q.id === String(rawId || ''));
      if (!found) continue;
      found.deliveredAt = now;
      found.deliveredTo = defaultTo;
      persistQuestionToCloud(found);
      ackedCount += 1;
    }
  }
  if (ackedCount > 0) saveQuestionsToDisk();
  res.json({ ok: true, ackedCount });
});

app.get('/api/admin/questions', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  const sorted = [...ASK_QUESTIONS].sort((a, b) => b.createdAt - a.createdAt);
  res.json({
    totalQuestions: sorted.length,
    pendingCount: sorted.filter((q) => !q.deliveredAt).length,
    storageMode,
    questions: sorted,
  });
});

app.get('/api/admin/leaderboard', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  res.json({ players: getLeaderboardRows(200), totalPlayers: LEADERBOARD.size, storageMode });
});

app.post('/api/admin/leaderboard/upsert', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  const body = req.body ?? {};
  const cleanName = typeof body.name === 'string' ? body.name.trim().slice(0, 40) : '';
  if (!cleanName || isIgnoredLeaderboardName(cleanName)) {
    return res.status(400).json({ detail: 'Enter a valid player name.' });
  }
  const oldKey = typeof body.playerKey === 'string' ? body.playerKey.trim().toLowerCase() : '';
  const newKey = cleanName.toLowerCase();
  const prev = LEADERBOARD.get(oldKey) || LEADERBOARD.get(newKey);
  if (oldKey && oldKey !== newKey && LEADERBOARD.has(oldKey)) {
    LEADERBOARD.delete(oldKey);
    deleteLeaderboardFromCloud(oldKey);
  }
  const wins = Math.max(0, Math.floor(Number(body.wins) || 0));
  const losses = Math.max(0, Math.floor(Number(body.losses) || 0));
  const draws = Math.max(0, Math.floor(Number(body.draws) || 0));
  const points = Math.max(0, Math.floor(Number(body.points) || 0));
  const entry = {
    playerKey: newKey,
    name: cleanName,
    discordId: body.discordId ? String(body.discordId) : (prev ? prev.discordId : null),
    wins,
    losses,
    draws,
    points,
    gamesPlayed: wins + losses + draws,
    updatedAt: Date.now(),
  };
  LEADERBOARD.set(newKey, entry);
  saveLeaderboardToDisk();
  persistLeaderboardToCloud(entry);
  res.json({ ok: true, players: getLeaderboardRows(200) });
});

app.delete('/api/admin/leaderboard/:key', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  const key = decodeURIComponent(String(req.params.key || '')).trim().toLowerCase();
  if (key && LEADERBOARD.has(key)) {
    LEADERBOARD.delete(key);
    saveLeaderboardToDisk();
    deleteLeaderboardFromCloud(key);
  }
  res.json({ ok: true, players: getLeaderboardRows(200) });
});

app.post('/api/admin/leaderboard/reset', (req, res) => {
  if (!isValidOwnerBearer(req)) {
    return res.status(401).json({ detail: 'Unauthorized. Owner login required.' });
  }
  LEADERBOARD.clear();
  saveLeaderboardToDisk();
  clearLeaderboardInCloud();
  res.json({ ok: true, players: [] });
});

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', activeGames: GAMES.size });
});

app.get('/api/rooms', (req, res) => {
  cleanupOldRooms();
  const clientKey = typeof req.query.clientKey === 'string' && req.query.clientKey.trim() ? req.query.clientKey.trim().slice(0, 64) : null;
  const rooms = Array.from(GAMES.values())
    .filter((room) => !room.finished)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, 30)
    .map((room) => {
      const mySeat = clientKey && room.white.claimedBy === clientKey ? 'w' : (clientKey && room.black.claimedBy === clientKey ? 'b' : null);
      const openSeat = room.mode === 'pvp' ? (!room.white.joined ? 'w' : (!room.black.joined ? 'b' : null)) : null;
      return {
        gameId: room.gameId,
        mode: room.mode,
        source: room.source,
        whiteName: room.white.name,
        blackName: room.black.name,
        whiteJoined: room.white.joined,
        blackJoined: room.black.joined,
        turn: room.turn,
        moveCount: room.history.length,
        finished: room.finished,
        winnerName: room.winnerName,
        statusText: room.statusText,
        updatedAt: room.updatedAt,
        openSeat,
        mySeat,
        myToken: mySeat === 'w' ? room.white.token : (mySeat === 'b' ? room.black.token : null),
      };
    });
  res.json({ rooms });
});

app.get('/api/leaderboard', (_req, res) => {
  res.json({
    players: getLeaderboardRows(50),
    totalPlayers: LEADERBOARD.size,
    scoring: { win: 3, draw: 1, loss: 0 },
    updatedAt: Date.now(),
  });
});

app.post('/api/leaderboard/report', (req, res) => {
  const body = req.body ?? {};
  const reportId = typeof body.reportId === 'string' ? body.reportId.trim().slice(0, 80) : '';
  if (reportId && REPORTED_MATCH_IDS.has(reportId)) {
    return res.json({ ok: true, duplicate: true, players: getLeaderboardRows(20) });
  }
  const whiteName = typeof body.whiteName === 'string' ? body.whiteName.trim().slice(0, 40) : '';
  const blackName = typeof body.blackName === 'string' ? body.blackName.trim().slice(0, 40) : '';
  const winnerSide = body.winnerSide === 'w' || body.winnerSide === 'b' || body.winnerSide === 'draw' ? body.winnerSide : null;
  if (!whiteName || !blackName || !winnerSide) {
    return res.status(400).json({ detail: 'Invalid match report payload.' });
  }
  if (reportId) {
    REPORTED_MATCH_IDS.add(reportId);
    if (REPORTED_MATCH_IDS.size > 500) {
      const first = REPORTED_MATCH_IDS.values().next().value;
      if (first) REPORTED_MATCH_IDS.delete(first);
    }
  }
  recordMatchResultToLeaderboard({
    whiteName,
    blackName,
    whiteId: body.whiteId ? String(body.whiteId) : null,
    blackId: body.blackId ? String(body.blackId) : null,
    winnerSide,
  });
  res.json({ ok: true, players: getLeaderboardRows(20) });
});

app.get('/api/chat/public', (_req, res) => {
  prunePublicChatIfIdle();
  res.json({
    messages: PUBLIC_CHAT,
    lastMessageAt: lastPublicChatAt,
    idleResetMs: PUBLIC_CHAT_IDLE_MS,
  });
});

app.get('/api/chat/public/events', (req, res) => {
  prunePublicChatIfIdle();
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  PUBLIC_CHAT_CLIENTS.add(res);
  res.write(`data: ${JSON.stringify({
    type: 'public_chat',
    messages: PUBLIC_CHAT,
    lastMessageAt: lastPublicChatAt,
    idleResetMs: PUBLIC_CHAT_IDLE_MS,
  })}\n\n`);

  const keepAlive = setInterval(() => {
    try {
      res.write(': ping\n\n');
    } catch {
      clearInterval(keepAlive);
    }
  }, 20000);

  req.on('close', () => {
    clearInterval(keepAlive);
    PUBLIC_CHAT_CLIENTS.delete(res);
  });
});

app.post('/api/chat/public', (req, res) => {
  prunePublicChatIfIdle();
  const ip = getClientIp(req);
  const body = req.body ?? {};
  const senderRaw = typeof body.sender === 'string' ? body.sender.trim().slice(0, 24) : '';
  const sender = senderRaw || IP_NAMES.get(ip) || 'Player';
  const text = typeof body.text === 'string' ? body.text.trim().slice(0, 280) : '';
  if (!text) {
    return res.status(400).json({ detail: 'Please type a message first.' });
  }

  const msg = {
    id: crypto.randomBytes(6).toString('hex'),
    sender,
    text,
    createdAt: Date.now(),
  };
  PUBLIC_CHAT.push(msg);
  if (PUBLIC_CHAT.length > 100) PUBLIC_CHAT = PUBLIC_CHAT.slice(-100);
  lastPublicChatAt = msg.createdAt;
  broadcastPublicChat();

  res.json({
    messages: PUBLIC_CHAT,
    lastMessageAt: lastPublicChatAt,
    idleResetMs: PUBLIC_CHAT_IDLE_MS,
  });
});

app.get('/api/profile', (req, res) => {
  const ip = getClientIp(req);
  const savedName = IP_NAMES.get(ip) ?? null;
  recordVisitor(req, savedName, req.originalUrl);
  const knownPlayers = Array.from(new Set(IP_NAMES.values())).filter((n) => n !== savedName);
  res.json({ name: savedName, knownPlayers });
});

app.post('/api/profile', (req, res) => {
  const rawName = typeof req.body?.name === 'string' ? req.body.name.trim().slice(0, 24) : '';
  if (!rawName) {
    return res.status(400).json({ detail: 'Please enter a valid name.' });
  }
  const ip = getClientIp(req);
  IP_NAMES.set(ip, rawName);
  saveProfilesToDisk();
  persistProfileToCloud(ip, rawName);
  recordVisitor(req, rawName, '/api/profile');
  const knownPlayers = Array.from(new Set(IP_NAMES.values())).filter((n) => n !== rawName);
  res.json({ name: rawName, knownPlayers });
});

app.get('/api/auth/me', (req, res) => {
  const auth = getAuthenticatedUser(req);
  if (!auth) {
    return res.json({ authenticated: false, user: null });
  }
  res.json({
    authenticated: true,
    user: toPublicUser(auth.account),
    expiresAt: auth.session.expiresAt,
  });
});

app.post('/api/auth/signup', (req, res) => {
  const ip = getClientIp(req);
  if (!checkAuthRateLimit(ip)) {
    return res.status(429).json({ detail: 'Too many attempts. Please wait a few minutes and try again.' });
  }
  const rawUsername = typeof req.body?.username === 'string' ? req.body.username.trim() : '';
  const password = typeof req.body?.password === 'string' ? req.body.password : '';
  const rememberMe = Boolean(req.body?.rememberMe !== false);

  if (!AUTH_USERNAME_REGEX.test(rawUsername)) {
    return res.status(400).json({ detail: 'Username must be 3–24 characters using letters, numbers, _, ., or -.' });
  }
  if (password.length < 6 || password.length > 128) {
    return res.status(400).json({ detail: 'Password must be between 6 and 128 characters.' });
  }
  const usernameLower = rawUsername.toLowerCase();
  if (USER_ACCOUNTS.has(usernameLower)) {
    return res.status(409).json({ detail: 'That username is already taken. Try logging in instead.' });
  }

  const now = Date.now();
  const { salt, hash } = hashOwnerPassword(password);
  const account = {
    username: rawUsername,
    usernameLower,
    passwordSalt: salt,
    passwordHash: hash,
    createdAt: now,
    lastLoginAt: now,
  };
  USER_ACCOUNTS.set(usernameLower, account);
  saveUserAccountsToDisk();
  persistUserAccountToCloud(account);

  IP_NAMES.set(ip, rawUsername);
  saveProfilesToDisk();
  persistProfileToCloud(ip, rawUsername);
  recordVisitor(req, rawUsername, '/api/auth/signup');

  const { token, record, ttlMs } = createUserSession(usernameLower, rememberMe);
  setUserSessionCookie(res, token, ttlMs);
  res.status(201).json({
    user: toPublicUser(account),
    token,
    expiresAt: record.expiresAt,
    storageMode,
  });
});

app.post('/api/auth/login', (req, res) => {
  const ip = getClientIp(req);
  if (!checkAuthRateLimit(ip)) {
    return res.status(429).json({ detail: 'Too many attempts. Please wait a few minutes and try again.' });
  }
  const rawUsername = typeof req.body?.username === 'string' ? req.body.username.trim() : '';
  const password = typeof req.body?.password === 'string' ? req.body.password : '';
  const rememberMe = Boolean(req.body?.rememberMe !== false);

  if (!rawUsername || !password) {
    return res.status(400).json({ detail: 'Please enter both your username and password.' });
  }
  const account = USER_ACCOUNTS.get(rawUsername.toLowerCase());
  if (!account) {
    return res.status(401).json({ detail: 'Invalid username or password.' });
  }
  const candidate = hashOwnerPassword(password, account.passwordSalt);
  if (!safeEqualText(candidate.hash, account.passwordHash)) {
    return res.status(401).json({ detail: 'Invalid username or password.' });
  }

  account.lastLoginAt = Date.now();
  saveUserAccountsToDisk();
  persistUserAccountToCloud(account);

  IP_NAMES.set(ip, account.username);
  saveProfilesToDisk();
  persistProfileToCloud(ip, account.username);
  recordVisitor(req, account.username, '/api/auth/login');

  const { token, record, ttlMs } = createUserSession(account.usernameLower, rememberMe);
  setUserSessionCookie(res, token, ttlMs);
  res.json({
    user: toPublicUser(account),
    token,
    expiresAt: record.expiresAt,
    storageMode,
  });
});

app.post('/api/auth/logout', (req, res) => {
  const { token, viaCookie } = extractUserToken(req);
  if (viaCookie && !hasValidCsrfGuard(req)) {
    return res.status(403).json({ detail: 'Invalid request origin.' });
  }
  if (token) {
    const tokenHash = sha256Hex(token);
    USER_SESSIONS.delete(tokenHash);
    deleteUserSessionFromCloud(tokenHash);
  }
  clearUserSessionCookie(res);
  res.json({ ok: true });
});

app.get('/api/ai/threads', (req, res) => {
  const owner = getAiChatOwner(req);
  const threads = Array.from(AI_CHATS.values())
    .filter((t) => t.ownerKey === owner.ownerKey)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, 30);
  const providers = getAiProvidersStatus();
  res.json({
    threads,
    ownerType: owner.ownerType,
    ownerLabel: owner.username || 'Guest IP',
    configured: providers.gemini.configured || providers.claude.configured || providers.grok.configured,
    providers,
    storageMode,
  });
});

app.get('/api/ai/threads/:id', (req, res) => {
  const owner = getAiChatOwner(req);
  const id = String(req.params.id || '').trim();
  const thread = AI_CHATS.get(id);
  if (!thread || thread.ownerKey !== owner.ownerKey) {
    return res.status(404).json({ detail: 'Chat not found.' });
  }
  res.json({ thread });
});

app.delete('/api/ai/threads/:id', (req, res) => {
  const owner = getAiChatOwner(req);
  if (owner.viaCookie && !hasValidCsrfGuard(req)) {
    return res.status(403).json({ detail: 'Invalid request origin.' });
  }
  const id = String(req.params.id || '').trim();
  const thread = AI_CHATS.get(id);
  if (!thread || thread.ownerKey !== owner.ownerKey) {
    return res.status(404).json({ detail: 'Chat not found.' });
  }
  AI_CHATS.delete(id);
  saveAiChatsToDisk();
  deleteAiChatFromCloud(id);
  res.json({ ok: true });
});

app.post('/api/ai/chat', async (req, res) => {
  const owner = getAiChatOwner(req);
  if (owner.viaCookie && !hasValidCsrfGuard(req)) {
    return res.status(403).json({ detail: 'Invalid request origin.' });
  }
  if (!checkAiRateLimit(owner.ownerKey)) {
    return res.status(429).json({ detail: 'Too many messages sent quickly. Please wait a minute and try again.' });
  }
  const messageText = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
  const requestedThreadId = typeof req.body?.threadId === 'string' ? req.body.threadId.trim() : '';
  const reasoning = Boolean(req.body?.reasoning);
  const provider = normalizeAiProvider(req.body?.provider);
  const personality = normalizeAiPersonality(req.body?.personality);
  const persona = AI_PERSONALITY_META[personality];
  if (!messageText) return res.status(400).json({ detail: 'Please enter a message.' });
  if (messageText.length > 4000) return res.status(400).json({ detail: 'Message must be 4000 characters or fewer.' });

  let thread = null;
  if (requestedThreadId) {
    const existing = AI_CHATS.get(requestedThreadId);
    if (!existing || existing.ownerKey !== owner.ownerKey) {
      return res.status(404).json({ detail: 'Chat session not found.' });
    }
    thread = existing;
  }

  const baseRole = reasoning
    ? 'You are TEST AI BOT, the AI companion built inside the Tie Discord Bot & Web Arena website. Think thoroughly while staying in character. Always reply in the same language the user uses (including Hinglish when asked in Hinglish).'
    : 'You are TEST AI BOT, the AI companion built inside the Tie Discord Bot & Web Arena website. Keep replies fast, crisp, and easy to read while staying firmly in character. Always reply in the same language the user uses (including Hinglish when asked in Hinglish).';
  const systemPrompt = baseRole + '\n\nActive Personality: ' + persona.label + ' (' + persona.vibe + ').\nPersonality Instructions: ' + persona.prompt + '\nStay consistent with this personality on every reply unless the user switches modes.';
  const priorMessages = thread ? thread.messages.slice(reasoning ? -20 : -12) : [];
  const normalizedPrior = [];
  for (const m of priorMessages) {
    if (normalizedPrior.length === 0 && m.role !== 'user') continue;
    const last = normalizedPrior[normalizedPrior.length - 1];
    if (last && last.role === m.role) last.content += '\n\n' + m.text;
    else normalizedPrior.push({ role: m.role, content: m.text });
  }
  if (normalizedPrior.length > 0 && normalizedPrior[normalizedPrior.length - 1].role === 'user') {
    normalizedPrior.pop();
  }

  try {
    let replyText = '';
    if (provider === 'gemini') {
      const ai = getGeminiClient();
      if (!ai) {
        return res.status(503).json({ detail: 'Gemini is not configured yet. Add GEMINI_API_KEY in Render Environment Variables and try again.' });
      }
      const promptInput =
        normalizedPrior.length === 0
          ? messageText
          : ['Conversation so far:', ...normalizedPrior.map((m) => (m.role === 'user' ? 'User: ' : 'TEST AI BOT: ') + m.content), 'User: ' + messageText, 'Reply concisely and helpfully as TEST AI BOT.'].join('\n\n');
      const geminiModel = reasoning ? 'gemini-helium' : 'gemini-3.5-flash-lite';
      const interaction = await ai.interactions.create({
        model: geminiModel,
        input: promptInput,
        system_instruction: systemPrompt,
        generation_config: { thinking_level: reasoning ? 'high' : 'minimal' },
        store: false,
      });
      replyText = (interaction.output_text || '').trim();
    } else if (provider === 'claude') {
      const second = resolveCloudflareOrClaudeConfig();
      if (second.isCloudflare) {
        if (!second.accountId || !second.apiKey) {
          return res.status(503).json({
            detail: 'Cloudflare Workers AI is not configured yet. Add both CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in Render Environment Variables.',
          });
        }
        if (!/^[a-zA-Z0-9_-]{8,64}$/.test(second.accountId)) {
          return res.status(400).json({ detail: 'Invalid CLOUDFLARE_ACCOUNT_ID format.' });
        }
        const cfUrl = 'https://api.cloudflare.com/client/v4/accounts/' + encodeURIComponent(second.accountId) + '/ai/run/' + second.model;
        const apiRes = await fetch(cfUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + second.apiKey },
          signal: AbortSignal.timeout(45000),
          body: JSON.stringify({
            messages: [{ role: 'system', content: systemPrompt }, ...normalizedPrior, { role: 'user', content: messageText }],
            max_tokens: reasoning ? 2048 : 700,
          }),
        });
        const data = await apiRes.json().catch(() => ({}));
        if (!apiRes.ok || data.success === false) {
          throw new Error('CLOUDFLARE_ERROR:' + apiRes.status + ':' + (data?.errors?.[0]?.message || 'HTTP ' + apiRes.status));
        }
        replyText = String(data?.result?.response || data?.result?.output || data?.result?.choices?.[0]?.message?.content || '').trim();
      } else {
        const apiRes = await fetch('https://api.anthropic.com/v1/messages', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'x-api-key': second.apiKey, 'anthropic-version': '2023-06-01' },
          signal: AbortSignal.timeout(45000),
          body: JSON.stringify({
            model: second.model,
            max_tokens: reasoning ? 4096 : 1024,
            system: systemPrompt,
            messages: [...normalizedPrior, { role: 'user', content: messageText }],
          }),
        });
        const data = await apiRes.json().catch(() => ({}));
        if (!apiRes.ok) throw new Error('CLAUDE_ERROR:' + apiRes.status + ':' + (data?.error?.message || 'HTTP ' + apiRes.status));
        replyText = Array.isArray(data.content) ? data.content.filter((b) => b && b.type === 'text' && typeof b.text === 'string').map((b) => b.text).join('\n').trim() : '';
      }
    } else {
      const third = resolveGrokOrGroqConfig();
      if (!third.apiKey) {
        return res.status(503).json({ detail: 'Grok/Groq is not configured yet. Add GROQ_API_KEY (from console.groq.com) or XAI_API_KEY (from console.x.ai) in Render Environment Variables.' });
      }
      const runOpenAiCompat = async (modelId) => {
        const r = await fetch(third.endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + third.apiKey },
          signal: AbortSignal.timeout(45000),
          body: JSON.stringify({
            model: modelId,
            max_tokens: reasoning ? 4096 : 1024,
            messages: [{ role: 'system', content: systemPrompt }, ...normalizedPrior, { role: 'user', content: messageText }],
          }),
        });
        const json = await r.json().catch(() => ({}));
        return { ok: r.ok, status: r.status, json };
      };
      let activeModel = third.isGroq ? await resolveLiveGroqModel(third.apiKey, false) : third.model;
      let attempt = await runOpenAiCompat(activeModel);
      if (!attempt.ok && third.isGroq) {
        const firstErr = typeof attempt.json?.error === 'string' ? attempt.json.error : (attempt.json?.error?.message || '');
        if (/does not exist|model_not_found|decommission|not found|access to it/i.test(firstErr)) {
          const refreshedModel = await resolveLiveGroqModel(third.apiKey, true);
          if (refreshedModel && refreshedModel !== activeModel) {
            activeModel = refreshedModel;
            attempt = await runOpenAiCompat(activeModel);
          }
        }
      }
      if (!attempt.ok) throw new Error((third.isGroq ? 'GROQ' : 'GROK') + '_ERROR:' + attempt.status + ':' + (typeof attempt.json?.error === 'string' ? attempt.json.error : (attempt.json?.error?.message || 'HTTP ' + attempt.status)));
      replyText = String(attempt.json?.choices?.[0]?.message?.content || '').trim();
    }

    if (!replyText) {
      const thirdLabel = provider === 'grok' ? resolveGrokOrGroqConfig().label : provider === 'claude' ? 'Claude' : 'Gemini';
      return res.status(502).json({ detail: thirdLabel + ' returned an empty response. Please try again.' });
    }
    const now = Date.now();
    if (!thread) {
      const cleanTitle = messageText.replace(/\s+/g, ' ').slice(0, 48) + (messageText.length > 48 ? '...' : '');
      thread = {
        id: 'chat_' + crypto.randomBytes(8).toString('hex'),
        ownerKey: owner.ownerKey,
        username: owner.username,
        ip: owner.ip,
        title: cleanTitle || 'New Chat',
        lastProvider: provider,
        lastPersonality: personality,
        messages: [],
        createdAt: now,
        updatedAt: now,
      };
    }
    thread.username = owner.username || thread.username;
    thread.ip = owner.ip || thread.ip;
    thread.lastProvider = provider;
    thread.lastPersonality = personality;
    thread.messages.push(
      { id: crypto.randomBytes(6).toString('hex'), role: 'user', text: messageText, createdAt: now },
      { id: crypto.randomBytes(6).toString('hex'), role: 'assistant', text: replyText, provider, personality, createdAt: Date.now() }
    );
    if (thread.messages.length > 100) thread.messages = thread.messages.slice(-100);
    thread.updatedAt = Date.now();
    AI_CHATS.set(thread.id, thread);
    const ownerThreads = Array.from(AI_CHATS.values()).filter((t) => t.ownerKey === owner.ownerKey).sort((a, b) => b.updatedAt - a.updatedAt);
    for (const old of ownerThreads.slice(30)) {
      AI_CHATS.delete(old.id);
      deleteAiChatFromCloud(old.id);
    }
    saveAiChatsToDisk();
    persistAiChatToCloud(thread);
    recordVisitor(req, owner.username, '/api/ai/chat');
    res.json({ thread, reply: replyText, provider, personality, providers: getAiProvidersStatus(), configured: true });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Upstream AI error';
    console.error('[AI Chat:' + provider + '] Error:', msg);
    const secondCfg = resolveCloudflareOrClaudeConfig();
    const thirdCfg = resolveGrokOrGroqConfig();
    const envName = provider === 'claude' ? secondCfg.envName : provider === 'grok' ? thirdCfg.envName : 'GEMINI_API_KEY';
    const label = provider === 'claude' ? secondCfg.label : provider === 'grok' ? thirdCfg.label : 'Gemini';
    const cleanDetail = msg
      .replace(/^(CLOUDFLARE|CLAUDE|GROK|GROQ)_ERROR:\d+:/, '')
      .replace(/(sk-|gsk_|xai-|AIza|cfut_)[A-Za-z0-9_-]{8,}/g, '[redacted]')
      .replace(/Bearer\s+[^\s"']+/gi, 'Bearer [redacted]')
      .trim()
      .slice(0, 220);
    if (/credit balance|billing|insufficient_quota|payment required/i.test(msg)) {
      return res.status(402).json({ detail: label + ': ' + (cleanDetail || 'API billing/credits are required on your account.') });
    }
    if (/API_KEY_INVALID|PERMISSION_DENIED|invalid x-api-key|Incorrect API key|authentication_error|\b401\b|\b403\b/i.test(msg)) {
      return res.status(502).json({ detail: label + ' API key error. Please verify ' + envName + '.' });
    }
    if (/RESOURCE_EXHAUSTED|rate limit|\b429\b/i.test(msg)) {
      return res.status(429).json({ detail: label + ' quota/rate limit reached right now. Please try again shortly.' });
    }
    res.status(502).json({
      detail: cleanDetail && cleanDetail !== 'Upstream AI error'
        ? label + ' error: ' + cleanDetail
        : 'Could not reach ' + label + ' right now. Please try again.',
    });
  }
});

app.post('/api/games', (req, res) => {
  const body = req.body ?? {};
  const mode = body.mode === 'ai' ? 'ai' : 'pvp';
  const source = body.source === 'discord' ? 'discord' : 'web';
  const creatorSide = body.creatorSide === 'b' ? 'b' : 'w';
  const clientKey = typeof body.clientKey === 'string' && body.clientKey.trim() ? body.clientKey.trim().slice(0, 64) : null;

  const rawWhite = typeof body.whiteName === 'string' ? body.whiteName.trim().slice(0, 40) : '';
  const rawBlack = typeof body.blackName === 'string' ? body.blackName.trim().slice(0, 40) : '';

  let whiteName = rawWhite || 'Player 1';
  let blackName = mode === 'ai' ? 'Tie AI' : (rawBlack || 'Player 2');
  let whiteJoined = true;
  let blackJoined = true;
  let whiteClaimedBy = null;
  let blackClaimedBy = null;

  if (source === 'web' && mode === 'pvp') {
    if (creatorSide === 'b') {
      whiteName = rawWhite || 'Waiting for opponent...';
      whiteJoined = Boolean(rawWhite);
      blackName = rawBlack || 'Player 2';
      blackJoined = true;
      blackClaimedBy = clientKey;
    } else {
      whiteName = rawWhite || 'Player 1';
      whiteJoined = true;
      whiteClaimedBy = clientKey;
      blackName = rawBlack || 'Waiting for opponent...';
      blackJoined = Boolean(rawBlack);
    }
  } else if (source === 'web' && mode === 'ai') {
    whiteClaimedBy = clientKey;
  }

  if (source === 'web') {
    const creatorName = creatorSide === 'b' ? rawBlack : rawWhite;
    if (creatorName) recordVisitor(req, creatorName, '/api/games');
  }

  const gameId = crypto.randomBytes(4).toString('hex');
  const chess = new Chess();

  const now = Date.now();
  const room = {
    gameId,
    mode,
    source,
    fen: chess.fen(),
    turn: 'White',
    history: [],
    lastMove: null,
    lastMoveNote: whiteJoined && blackJoined
      ? `Waiting for ${whiteName}'s opening move on Website...`
      : 'Match room created! Share the invite link so your opponent can choose their name and join.',
    finished: false,
    winnerName: null,
    endReason: null,
    statusText: `${whiteName}'s turn (White)`,
    resignedColor: null,
    version: 1,
    chat: [],
    chatVersion: 0,
    statsRecorded: false,
    createdAt: now,
    lastMoveAt: now,
    updatedAt: now,
    anyConnected: source === 'web',
    white: {
      id: body.whiteId ? String(body.whiteId) : null,
      name: whiteName,
      token: crypto.randomBytes(12).toString('base64url'),
      joined: whiteJoined,
      claimedBy: whiteClaimedBy,
      connections: 0,
      everConnected: false,
      lastActiveAt: now,
      left: false,
    },
    black: {
      id: body.blackId ? String(body.blackId) : null,
      name: blackName,
      token: mode === 'ai' ? null : crypto.randomBytes(12).toString('base64url'),
      joined: blackJoined,
      claimedBy: blackClaimedBy,
      connections: 0,
      everConnected: false,
      lastActiveAt: now,
      left: false,
    },
  };

  GAMES.set(gameId, room);
  const creatorToken = source === 'web' && mode === 'pvp' && creatorSide === 'b' ? room.black.token : room.white.token;
  res.json({
    gameId,
    whiteToken: room.white.token,
    blackToken: room.black.token,
    game: toPublicView(room, creatorToken, clientKey),
  });
});

app.post('/api/games/:id/join', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found or expired' });

  const body = req.body ?? {};
  const token = typeof body.token === 'string' ? body.token : null;
  const clientKey = typeof body.clientKey === 'string' && body.clientKey.trim() ? body.clientKey.trim().slice(0, 64) : null;
  const rawName = typeof body.name === 'string' ? body.name.trim().slice(0, 24) : '';
  if (!rawName) return res.status(400).json({ detail: 'Please enter your name to join.' });

  let seat = null;
  if (token && token === room.white.token) seat = room.white;
  else if (token && room.black.token && token === room.black.token) seat = room.black;
  if (!seat) return res.status(403).json({ detail: 'Invalid invite link for joining.' });

  if (seat.joined && seat.claimedBy && clientKey && seat.claimedBy !== clientKey) {
    return res.status(403).json({ detail: 'This match seat is already taken by another player.' });
  }

  seat.name = rawName;
  seat.joined = true;
  seat.left = false;
  seat.lastActiveAt = Date.now();
  room.anyConnected = true;
  if (clientKey) seat.claimedBy = clientKey;
  recordVisitor(req, rawName, '/game/' + room.gameId);

  const chess = new Chess(room.fen);
  recomputeStatus(room, chess);
  if (room.history.length === 0) room.lastMoveNote = `👋 **${rawName}** joined the match!`;
  room.version += 1;
  room.updatedAt = Date.now();

  broadcastRoom(room);
  res.json(toPublicView(room, token, clientKey));
});

app.post('/api/games/:id/join-open', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found or expired' });
  if (room.mode !== 'pvp' || room.finished) return res.status(400).json({ detail: 'This room is not open for joining.' });

  const body = req.body ?? {};
  const clientKey = typeof body.clientKey === 'string' && body.clientKey.trim() ? body.clientKey.trim().slice(0, 64) : null;
  const rawName = typeof body.name === 'string' ? body.name.trim().slice(0, 24) : '';
  if (!rawName) return res.status(400).json({ detail: 'Please enter your name to join.' });

  let seat = null;
  if (!room.white.joined) seat = room.white;
  else if (!room.black.joined) seat = room.black;
  if (!seat) return res.status(409).json({ detail: 'Room already has two players.' });

  seat.name = rawName;
  seat.joined = true;
  seat.left = false;
  seat.lastActiveAt = Date.now();
  room.anyConnected = true;
  if (clientKey) seat.claimedBy = clientKey;
  recordVisitor(req, rawName, '/game/' + room.gameId);

  const chess = new Chess(room.fen);
  recomputeStatus(room, chess);
  if (room.history.length === 0) room.lastMoveNote = `👋 **${rawName}** joined the match!`;
  room.version += 1;
  room.updatedAt = Date.now();

  broadcastRoom(room);
  res.json({ token: seat.token, game: toPublicView(room, seat.token, clientKey) });
});

app.post('/api/games/:id/leave', (req, res) => {
  const gameId = String(req.params.id);
  const room = GAMES.get(gameId);
  if (!room) return res.json({ ok: true, deleted: true });

  const token = typeof req.body?.token === 'string' ? req.body.token : null;
  const transient = Boolean(req.body?.transient);
  let seat = null;
  if (token && token === room.white.token) seat = room.white;
  else if (token && room.black.token && token === room.black.token) seat = room.black;
  if (!seat) return res.json({ ok: true, deleted: false });

  const now = Date.now();
  seat.connections = 0;
  seat.lastActiveAt = now;

  if (transient) {
    if (room.mode === 'ai' && !room.finished) {
      seat.everConnected = true;
      scheduleCleanupSoon(AI_DISCONNECT_GRACE_MS + 250);
    }
    return res.json({ ok: true, deleted: false, transient: true });
  }

  seat.left = true;

  if (isRoomAbandoned(room, now)) {
    deleteRoom(gameId);
    return res.json({ ok: true, deleted: true });
  }

  if (!room.finished) {
    room.lastMoveNote = `👋 **${seat.name}** left the room.`;
    room.version += 1;
    room.updatedAt = now;
    broadcastRoom(room);
  }
  res.json({ ok: true, deleted: false });
});

app.get('/api/games/:id', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) {
    res.status(404).json({ detail: 'Match not found or expired' });
    return;
  }
  const token = typeof req.query.token === 'string' ? req.query.token : null;
  const clientKey = typeof req.query.clientKey === 'string' ? req.query.clientKey : null;
  if (token && token === room.white.token && !room.white.left) {
    room.white.lastActiveAt = Date.now();
    room.anyConnected = true;
  } else if (token && room.black.token && token === room.black.token && !room.black.left) {
    room.black.lastActiveAt = Date.now();
    room.anyConnected = true;
  }
  res.json(toPublicView(room, token, clientKey));
});

app.get('/api/games/:id/events', (req, res) => {
  const gameId = String(req.params.id);
  const room = GAMES.get(gameId);
  if (!room) {
    res.status(404).json({ detail: 'Match not found' });
    return;
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  const clients = ROOM_CLIENTS.get(gameId) ?? new Set();
  clients.add(res);
  ROOM_CLIENTS.set(gameId, clients);

  const token = typeof req.query.token === 'string' ? req.query.token : null;
  let seat = null;
  if (token && token === room.white.token) seat = room.white;
  else if (token && room.black.token && token === room.black.token) seat = room.black;
  if (seat) {
    seat.connections += 1;
    seat.everConnected = true;
    seat.lastActiveAt = Date.now();
    seat.left = false;
    room.anyConnected = true;
  }

  res.write(`data: ${JSON.stringify({ type: 'state', game: toPublicView(room, token) })}\n\n`);

  const keepAlive = setInterval(() => {
    if (seat && !seat.left) {
      seat.lastActiveAt = Date.now();
    }
    try {
      res.write(': ping\n\n');
    } catch {
      clearInterval(keepAlive);
    }
  }, 10000);

  req.on('close', () => {
    clearInterval(keepAlive);
    clients.delete(res);
    if (seat) {
      seat.connections = Math.max(0, seat.connections - 1);
      seat.lastActiveAt = Date.now();
      if (room.mode === 'ai' && seat.connections === 0 && !room.finished) {
        scheduleCleanupSoon(AI_DISCONNECT_GRACE_MS + 250);
      }
    }
  });
});

app.get('/api/games/:id/chat', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found or expired' });
  res.json({ messages: room.chat, chatVersion: room.chatVersion });
});

app.post('/api/games/:id/chat', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found or expired' });
  const body = req.body ?? {};
  const token = typeof body.token === 'string' ? body.token : null;
  const clientKey = typeof body.clientKey === 'string' && body.clientKey.trim() ? body.clientKey.trim().slice(0, 64) : null;
  const rawSeat = isRoomPlayerToken(room, token);
  let activeSeat = rawSeat;
  if (rawSeat === 'w') {
    const takenByOther = room.white.joined && Boolean(room.white.claimedBy) && Boolean(clientKey) && room.white.claimedBy !== clientKey;
    if (takenByOther) activeSeat = null;
  } else if (rawSeat === 'b') {
    const takenByOther = room.black.joined && Boolean(room.black.claimedBy) && Boolean(clientKey) && room.black.claimedBy !== clientKey;
    if (takenByOther) activeSeat = null;
  }

  const text = typeof body.text === 'string' ? body.text.trim().slice(0, 280) : '';
  if (!text) return res.status(400).json({ detail: 'Please type a message first.' });

  let sender;
  let side;
  if (activeSeat === 'w') {
    sender = room.white.name;
    side = 'w';
  } else if (activeSeat === 'b') {
    sender = room.black.name;
    side = 'b';
  } else {
    const senderRaw = typeof body.sender === 'string' ? body.sender.trim().slice(0, 24) : '';
    sender = senderRaw || IP_NAMES.get(getClientIp(req)) || 'Spectator';
    side = 'spectator';
  }

  room.chat.push({
    id: crypto.randomBytes(6).toString('hex'),
    sender,
    side,
    text,
    createdAt: Date.now(),
  });
  if (room.chat.length > 120) room.chat = room.chat.slice(-120);
  room.chatVersion += 1;
  room.updatedAt = Date.now();

  broadcastRoom(room, { type: 'room_chat_ping', chatVersion: room.chatVersion });
  res.json({ messages: room.chat, chatVersion: room.chatVersion });
});

app.post('/api/games/:id/move', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found or expired' });
  if (room.finished) return res.status(400).json({ detail: 'Match is already finished' });

  const body = req.body ?? {};
  const token = typeof body.token === 'string' ? body.token : null;
  const fromSq = String(body.fromSq || body.from_sq || '').trim().toLowerCase();
  const toSq = String(body.toSq || body.to_sq || '').trim().toLowerCase();
  const promotion = String(body.promotion || 'q').trim().toLowerCase() || 'q';

  const chess = new Chess(room.fen);
  const expectedToken = chess.turn() === 'w' ? room.white.token : room.black.token;
  if (expectedToken && token !== expectedToken) {
    return res.status(403).json({ detail: 'Not your turn or invalid player link' });
  }

  const moverColor = chess.turn() === 'w' ? 'White' : 'Black';
  const moverName = moverColor === 'White' ? room.white.name : room.black.name;

  let move;
  try {
    move = chess.move({ from: fromSq, to: toSq, promotion });
  } catch {
    return res.status(400).json({ detail: 'Illegal move!' });
  }

  room.history.push(move.san);
  let note = `${moverColor === 'White' ? '⚪' : '⚫'} **${moverName}** played **${move.san}** (${fromSq} → ${toSq})`;
  let lastMove = { from: fromSq, to: toSq, san: move.san, player: moverName };

  if (room.mode === 'ai' && !chess.isGameOver() && chess.turn() === 'b') {
    const aiMove = pickSmartAiMove(chess);
    if (aiMove) {
      chess.move(aiMove);
      room.history.push(aiMove.san);
      note += `\n⚫ **Tie AI 🤖** replied **${aiMove.san}** (${aiMove.from} → ${aiMove.to})`;
      lastMove = { from: aiMove.from, to: aiMove.to, san: aiMove.san, player: 'Tie AI' };
    }
  }

  if (token && token === room.white.token) {
    room.white.left = false;
    room.white.lastActiveAt = Date.now();
  } else if (token && room.black.token && token === room.black.token) {
    room.black.left = false;
    room.black.lastActiveAt = Date.now();
  }
  const moveNow = Date.now();
  room.fen = chess.fen();
  room.lastMove = lastMove;
  room.lastMoveNote = note;
  room.version += 1;
  room.lastMoveAt = moveNow;
  room.updatedAt = moveNow;
  recomputeStatus(room, chess);
  maybeRecordFinishedRoom(room);

  broadcastRoom(room);
  res.json(toPublicView(room, token));
});

app.post('/api/games/:id/undo', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found' });
  if (room.finished) return res.status(400).json({ detail: 'Cannot undo a finished match' });

  const token = typeof req.body?.token === 'string' ? req.body.token : null;
  const isWhite = token === room.white.token;
  const isBlack = Boolean(room.black.token && token === room.black.token);
  if (!isWhite && !isBlack) return res.status(403).json({ detail: 'Only match players can undo' });
  if (room.history.length === 0) return res.status(400).json({ detail: 'No moves to undo' });

  const replay = new Chess();
  const drop = room.mode === 'ai' && room.turn === 'White' && room.history.length >= 2 ? 2 : 1;
  const kept = room.history.slice(0, Math.max(0, room.history.length - drop));
  let last = null;
  for (const san of kept) last = replay.move(san);

  const actor = isWhite ? room.white.name : room.black.name;
  room.fen = replay.fen();
  room.history = kept;
  room.lastMove = last ? { from: last.from, to: last.to, san: last.san, player: '' } : null;
  room.lastMoveNote = `↶ **${actor}** undid the last move.`;
  const undoNow = Date.now();
  room.version += 1;
  room.lastMoveAt = undoNow;
  room.updatedAt = undoNow;
  recomputeStatus(room, replay);

  broadcastRoom(room);
  res.json(toPublicView(room, token));
});

app.post('/api/games/:id/resign', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found' });

  const token = typeof req.body?.token === 'string' ? req.body.token : null;
  if (room.finished) return res.json(toPublicView(room, token));

  if (token === room.white.token) room.resignedColor = 'White';
  else if (room.black.token && token === room.black.token) room.resignedColor = 'Black';
  else return res.status(403).json({ detail: 'Only match players can resign' });

  const chess = new Chess(room.fen);
  recomputeStatus(room, chess);
  maybeRecordFinishedRoom(room);
  room.lastMoveNote = `🏳️ ${room.endReason}!`;
  room.version += 1;
  room.updatedAt = Date.now();

  broadcastRoom(room);
  res.json(toPublicView(room, token));
});

app.post('/api/games/:id/rematch', (req, res) => {
  const room = GAMES.get(String(req.params.id));
  if (!room) return res.status(404).json({ detail: 'Match not found' });

  const token = typeof req.body?.token === 'string' ? req.body.token : null;
  const isWhite = token === room.white.token;
  const isBlack = Boolean(room.black.token && token === room.black.token);
  if (!isWhite && !isBlack) return res.status(403).json({ detail: 'Only match players can start a rematch' });

  const fresh = new Chess();
  room.fen = fresh.fen();
  room.turn = 'White';
  room.history = [];
  room.lastMove = null;
  room.resignedColor = null;
  room.statsRecorded = false;
  room.white.left = false;
  room.black.left = false;
  room.lastMoveNote = '🔄 Rematch started! White moves first.';
  const rematchNow = Date.now();
  room.version += 1;
  room.lastMoveAt = rematchNow;
  room.updatedAt = rematchNow;
  recomputeStatus(room, fresh);

  broadcastRoom(room);
  res.json(toPublicView(room, token));
});

app.get('/api/config', (_req, res) => {
  const rawInvite = String(process.env.VITE_DISCORD_BOT_INVITE_URL || process.env.DISCORD_BOT_INVITE_URL || '').trim();
  const rawClientId = String(process.env.VITE_DISCORD_CLIENT_ID || process.env.DISCORD_CLIENT_ID || '').replace(/\D/g, '');
  let inviteUrl = '';
  if (rawInvite.startsWith('https://discord.com/oauth2/authorize')) {
    inviteUrl = rawInvite;
  } else if (/^\d{17,20}$/.test(rawClientId)) {
    inviteUrl = `https://discord.com/oauth2/authorize?client_id=${rawClientId}&permissions=309506600000&scope=bot%20applications.commands`;
  }
  res.json({ inviteUrl });
});

const chessHtmlPath = path.join(__dirname, 'public', 'chess.html');
const indexHtmlPath = path.join(__dirname, 'public', 'index.html');
function sendChessOrIndex(res) {
  if (fs.existsSync(chessHtmlPath)) {
    return res.sendFile(chessHtmlPath);
  }
  return res.sendFile(indexHtmlPath);
}

app.get(['/chess', '/chess/', '/play/:id'], (_req, res) => {
  sendChessOrIndex(res);
});

app.get('/', (req, res) => {
  if (req.query && req.query.game) {
    return sendChessOrIndex(res);
  }
  res.sendFile(indexHtmlPath);
});

app.use(express.static(path.join(__dirname, 'public')));
app.get('*', (req, res) => {
  if (req.query && req.query.game) {
    return sendChessOrIndex(res);
  }
  res.sendFile(indexHtmlPath);
});

const port = Number(process.env.PORT || 3000);
initPersistentStorage().finally(() => {
  app.listen(port, '0.0.0.0', () => {
    console.log(`Tie Bot & Chess Website running on http://0.0.0.0:${port}`);
  });
});
