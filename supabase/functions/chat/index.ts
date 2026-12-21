// 사내 규정 챗봇: 질문과 가까운 규정을 찾아(임베딩 검색) Gemini로 답변을 만든다.
// 로그인한 사용자만 호출할 수 있다.
import { createClient } from 'npm:@supabase/supabase-js@2';

const EMBED_MODEL = 'gemini-embedding-2';
const CHAT_MODEL = 'gemini-3.5-flash-lite';
const DIMENSIONS = 768; // data.embedding 컬럼 크기와 같아야 함
const MATCH_COUNT = 4; // 답변에 참고할 규정 수
const MAX_QUESTION_LENGTH = 500;
const MAX_HISTORY = 8; // 이전 대화는 최근 8개 메시지까지만 보냄

const SYSTEM_PROMPT = `당신은 회사의 사내 규정 안내 챗봇입니다.
규칙:
1. 사용자 메시지에 함께 제공되는 [참고 규정]의 내용만 근거로 한국어로 답하세요.
2. 참고 규정에 답이 없으면 추측하지 말고 "등록된 규정에서는 해당 내용을 찾을 수 없습니다. 담당 부서에 문의해 주세요."라고 답하세요.
3. 규정에 나온 숫자, 기한, 승인 절차는 바꾸지 말고 정확히 전달하세요.
4. 2~5문장으로 간결하게 답하고, 마크다운 기호(**, #, 글머리표 등) 없이 평문으로 쓰세요.
5. 답변의 맨 마지막 줄에는 근거로 사용한 규정 번호를 "[근거: 4, 5]" 형식으로 쓰세요. 사용한 규정이 없으면 "[근거: 없음]"이라고 쓰세요.`;

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};

const json = (body: unknown, status = 200) =>
  Response.json(body, { status, headers: corsHeaders });

// 새 키(JSON 사전)를 먼저 쓰고, 없으면 예전 키를 쓴다.
function apiKey(jsonEnv: string, legacyEnv: string): string {
  try {
    const key = JSON.parse(Deno.env.get(jsonEnv) ?? '{}').default;
    if (key) return key;
  } catch { /* 예전 키로 */ }
  return Deno.env.get(legacyEnv) ?? '';
}

type ChatMessage = { role: 'user' | 'assistant'; text: string };
type Match = { id: number; title: string; content: string; category: string; similarity: number };

async function gemini(path: string, body: unknown, key: string) {
  const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Gemini ${path} 오류 (${res.status}): ${await res.text()}`);
  return res.json();
}

// 대화 형식 검사: user/assistant 메시지 배열, 마지막은 user
function parseMessages(input: unknown): ChatMessage[] | null {
  if (!Array.isArray(input) || input.length === 0) return null;
  const messages = input.slice(-MAX_HISTORY).map((m) => ({
    role: m?.role === 'assistant' ? 'assistant' : 'user',
    text: typeof m?.text === 'string' ? m.text.trim().slice(0, 2000) : '',
  })) as ChatMessage[];
  // Gemini 대화는 user로 시작해야 함
  while (messages.length && messages[0].role !== 'user') messages.shift();
  const last = messages.at(-1);
  if (!last || last.role !== 'user' || !last.text || last.text.length > MAX_QUESTION_LENGTH) return null;
  return messages.filter((m) => m.text);
}

Deno.serve(async (req) => {
  if (req.method === 'OPTIONS') return new Response('ok', { headers: corsHeaders });
  if (req.method !== 'POST') return json({ error: 'POST로 호출하세요.' }, 405);

  const geminiKey = Deno.env.get('GEMINI_API_KEY');
  if (!geminiKey) return json({ error: 'GEMINI_API_KEY 비밀값이 설정되지 않았습니다.' }, 500);

  const url = Deno.env.get('SUPABASE_URL')!;

  // 로그인한 사용자인지 확인
  const token = req.headers.get('Authorization')?.replace(/^Bearer\s+/i, '');
  if (!token) return json({ error: '로그인이 필요합니다.' }, 401);
  const authClient = createClient(url, apiKey('SUPABASE_PUBLISHABLE_KEYS', 'SUPABASE_ANON_KEY'));
  const { data: { user }, error: authError } = await authClient.auth.getUser(token);
  if (authError || !user) return json({ error: '로그인이 필요합니다.' }, 401);

  let body: { messages?: unknown };
  try {
    body = await req.json();
  } catch {
    return json({ error: '요청 형식이 올바르지 않습니다.' }, 400);
  }
  const messages = parseMessages(body.messages);
  if (!messages) {
    return json({ error: `질문은 1~${MAX_QUESTION_LENGTH}자로 입력해 주세요.` }, 400);
  }
  const question = messages.at(-1)!.text;

  try {
    // 1) 질문 임베딩. 후속 질문("그럼 해외는?")도 찾을 수 있게 최근 질문 2개를 함께 사용
    const searchText = messages.filter((m) => m.role === 'user').slice(-2).map((m) => m.text).join('\n');
    const embedRes = await gemini(`${EMBED_MODEL}:embedContent`, {
      model: `models/${EMBED_MODEL}`,
      content: { parts: [{ text: `task: search result | query: ${searchText}` }] },
      outputDimensionality: DIMENSIONS,
    }, geminiKey);
    const queryEmbedding: number[] = embedRes.embedding?.values;
    if (queryEmbedding?.length !== DIMENSIONS) throw new Error('질문 임베딩 차원이 올바르지 않습니다.');

    // 2) 가까운 규정 찾기 (전체 규정 대상, 서버 권한)
    const admin = createClient(url, apiKey('SUPABASE_SECRET_KEYS', 'SUPABASE_SERVICE_ROLE_KEY'), {
      auth: { persistSession: false },
    });
    const { data: matches, error: matchError } = await admin.rpc('match_data', {
      query_embedding: queryEmbedding,
      match_count: MATCH_COUNT,
    });
    if (matchError) throw new Error(`규정 검색 실패: ${matchError.message}`);

    const context = (matches as Match[])
      .map((m) => `[규정 ${m.id}] ${m.title} (${m.category})\n${m.content}`)
      .join('\n\n');

    // 3) 답변 생성. 이전 대화는 그대로, 마지막 질문에만 참고 규정을 붙임
    const contents = messages.slice(0, -1).map((m) => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: m.text }],
    }));
    contents.push({
      role: 'user',
      parts: [{ text: `[참고 규정]\n${context || '(없음)'}\n\n[질문]\n${question}` }],
    });

    const chatRes = await gemini(`${CHAT_MODEL}:generateContent`, {
      system_instruction: { parts: [{ text: SYSTEM_PROMPT }] },
      contents,
      generationConfig: { maxOutputTokens: 1024 },
    }, geminiKey);

    const raw: string = (chatRes.candidates?.[0]?.content?.parts ?? [])
      .filter((p: { thought?: boolean; text?: string }) => !p.thought && p.text)
      .map((p: { text: string }) => p.text)
      .join('')
      .trim();
    if (!raw) throw new Error(`빈 답변 (finishReason: ${chatRes.candidates?.[0]?.finishReason ?? '없음'})`);

    // 4) 마지막 줄의 [근거: ...]를 떼어 내서 출처로 정리
    const cite = raw.match(/\[근거:\s*([^\]]*)\]\s*$/);
    // "[근거: 4, 5]"뿐 아니라 "[근거: 규정 4]"처럼 써도 숫자만 뽑아냄
    const citedIds = new Set((cite?.[1].match(/\d+/g) ?? []).map(Number));
    const answer = (cite ? raw.slice(0, cite.index) : raw).replace(/\*\*/g, '').trim();
    const sources = (matches as Match[])
      .filter((m) => citedIds.has(m.id))
      .map(({ id, title, category }) => ({ id, title, category }));

    return json({ answer, sources });
  } catch (e) {
    console.error(e);
    return json({ error: '답변을 만들지 못했습니다. 잠시 후 다시 시도해 주세요.', detail: (e as Error).message }, 502);
  }
});
