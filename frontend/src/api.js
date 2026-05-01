const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const contentType = response.headers.get('content-type') || '';
  const payload = contentType.includes('application/json') ? await response.json() : await response.text();
  if (!response.ok) {
    const message = typeof payload === 'object' ? payload.detail || JSON.stringify(payload) : payload;
    throw new Error(message || `Request failed: ${response.status}`);
  }
  return payload;
}

export function getApiBase() {
  return API_BASE;
}

export function getHealth() {
  return request('/health');
}

export function reloadModel() {
  return request('/model/reload', { method: 'POST' });
}

export function listUsers() {
  return request('/users');
}

export function createUser(payload) {
  return request('/users', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getPoints(userId) {
  return request(`/points/${userId}`);
}

export function addPoints(payload) {
  return request('/points', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getLeaderboard() {
  return request('/leaderboard?limit=20');
}

export function getStatistics() {
  return request('/statistics');
}

export function getPredictions() {
  return request('/predictions?limit=25');
}

export function predictWaste(file, userId) {
  const data = new FormData();
  data.append('file', file);
  const query = userId ? `?user_id=${encodeURIComponent(userId)}` : '';
  return request(`/predict${query}`, {
    method: 'POST',
    body: data,
  });
}
