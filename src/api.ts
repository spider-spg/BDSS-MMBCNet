export const apiBase = import.meta.env.DEV
  ? (import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000').replace(/\/$/, '')
  : '';

const authTokenKey = 'mmbcnet.authToken';

export function readAuthToken(): string | null {
  return localStorage.getItem(authTokenKey) ?? sessionStorage.getItem(authTokenKey);
}

export function saveAuthToken(token: string, rememberMe: boolean): void {
  localStorage.removeItem(authTokenKey);
  sessionStorage.removeItem(authTokenKey);
  (rememberMe ? localStorage : sessionStorage).setItem(authTokenKey, token);
}

export function clearAuthToken(): void {
  localStorage.removeItem(authTokenKey);
  sessionStorage.removeItem(authTokenKey);
}
