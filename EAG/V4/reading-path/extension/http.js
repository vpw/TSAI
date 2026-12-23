// Shared request (retries, timeout) and server-sent-event reading for both providers.
export async function request(url, { name, headers, body, signal, fetchFn = fetch, onRetry, timeoutMs = 120000 }) {
  for (let attempt = 0; ; attempt++) {
    const limit = AbortSignal.timeout(timeoutMs);
    const res = await fetchFn(url, {
      method: body ? 'POST' : 'GET', signal: signal ? AbortSignal.any([signal, limit]) : limit,
      headers: { ...headers, ...(body && { 'Content-Type': 'application/json' }) },
      ...(body && { body: JSON.stringify(body) })
    }).catch(err => {
      if (err.name === 'TimeoutError') throw new Error(`${name} did not answer within ${timeoutMs / 1000} s. Try again, or pick another model.`);
      throw err;
    });
    if (res.ok) return res;
    const detail = await res.json().then(j => j.error?.message).catch(() => '') || res.statusText;
    if ((res.status === 429 || res.status >= 500) && attempt < 3) {
      const seconds = 5 * 2 ** attempt;
      onRetry?.(`${name} ${res.status} (${detail}). Retrying in ${seconds} s.`);
      await new Promise(r => setTimeout(r, seconds * 1000));
      signal?.throwIfAborted();
      continue;
    }
    throw new Error(`${name} ${res.status}: ${detail}`);
  }
}

export async function readEvents(res, onData) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  const take = line => {
    const data = line.startsWith('data:') ? line.slice(5).trim() : '';
    if (data && data !== '[DONE]') onData(JSON.parse(data));
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (buffer + value).split('\n');
    buffer = lines.pop();
    lines.forEach(l => take(l.trim()));
  }
  take(buffer.trim());
}
