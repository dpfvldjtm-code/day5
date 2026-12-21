// data 테이블에서 embedding이 비어 있는 규정을 찾아 Gemini로 임베딩을 만들어 저장한다.
// 로그인한 사용자만 호출할 수 있다. 이미 임베딩이 있는 규정은 건드리지 않는다.
import { createClient } from 'npm:@supabase/supabase-js@2';

const MODEL = 'gemini-embedding-2';
const DIMENSIONS = 768; // data.embedding 컬럼 크기와 같아야 함
const BATCH_SIZE = 50;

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

type Rule = { id: number; title: string; content: string | null };

// Gemini 문서 권장 형식: "title: {제목} | text: {내용}"
async function embed(rules: Rule[], geminiKey: string): Promise<number[][]> {
  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:batchEmbedContents`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': geminiKey },
      body: JSON.stringify({
        requests: rules.map((r) => ({
          model: `models/${MODEL}`,
          content: { parts: [{ text: `title: ${r.title} | text: ${r.content ?? ''}` }] },
          outputDimensionality: DIMENSIONS,
        })),
      }),
    },
  );
  if (!res.ok) {
    throw new Error(`Gemini API 오류 (${res.status}): ${await res.text()}`);
  }
  const { embeddings } = await res.json();
  if (!Array.isArray(embeddings) || embeddings.length !== rules.length) {
    throw new Error('Gemini 응답의 임베딩 개수가 요청과 다릅니다.');
  }
  return embeddings.map((e: { values: number[] }) => {
    if (e.values?.length !== DIMENSIONS) {
      throw new Error(`임베딩 차원이 ${DIMENSIONS}이 아닙니다: ${e.values?.length}`);
    }
    return e.values;
  });
}

Deno.serve(async (req) => {
  if (req.method === 'OPTIONS') return new Response('ok', { headers: corsHeaders });
  if (req.method !== 'POST') return json({ error: 'POST로 호출하세요.' }, 405);

  const geminiKey = Deno.env.get('GEMINI_API_KEY');
  if (!geminiKey) return json({ error: 'GEMINI_API_KEY 비밀값이 설정되지 않았습니다.' }, 500);

  const url = Deno.env.get('SUPABASE_URL')!;

  // 로그인한 사용자인지 확인 (공개 키만 가진 요청은 거절)
  const token = req.headers.get('Authorization')?.replace(/^Bearer\s+/i, '');
  if (!token) return json({ error: '로그인이 필요합니다.' }, 401);
  const authClient = createClient(url, apiKey('SUPABASE_PUBLISHABLE_KEYS', 'SUPABASE_ANON_KEY'));
  const { data: { user }, error: authError } = await authClient.auth.getUser(token);
  if (authError || !user) return json({ error: '로그인이 필요합니다.' }, 401);

  // 임베딩 저장은 관리자 권한으로 (사용자는 embedding 컬럼 수정 권한이 없음)
  const admin = createClient(url, apiKey('SUPABASE_SECRET_KEYS', 'SUPABASE_SERVICE_ROLE_KEY'), {
    auth: { persistSession: false },
  });

  const { data: rules, error } = await admin
    .from('data')
    .select('id, title, content')
    .is('embedding', null)
    .order('id');
  if (error) return json({ error: error.message }, 500);

  const embedded: number[] = [];
  try {
    for (let i = 0; i < rules.length; i += BATCH_SIZE) {
      const batch = rules.slice(i, i + BATCH_SIZE) as Rule[];
      const vectors = await embed(batch, geminiKey);

      for (let j = 0; j < batch.length; j++) {
        const rule = batch[j];
        // 그 사이에 제목·내용이 바뀌었다면 저장하지 않음 (다음 호출 때 새 내용으로 다시 만듦)
        let query = admin
          .from('data')
          .update({ embedding: JSON.stringify(vectors[j]) })
          .eq('id', rule.id)
          .eq('title', rule.title);
        query = rule.content === null ? query.is('content', null) : query.eq('content', rule.content);
        const { data: saved, error: updateError } = await query.select('id');
        if (updateError) throw new Error(`id ${rule.id} 저장 실패: ${updateError.message}`);
        if (saved.length > 0) embedded.push(rule.id);
      }
    }
  } catch (e) {
    return json({ error: (e as Error).message, embedded }, 502);
  }

  return json({ model: MODEL, dimensions: DIMENSIONS, embedded });
});
