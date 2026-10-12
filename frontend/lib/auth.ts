// lib/auth.ts — User session display helpers
//
// The session JWT is stored in an httpOnly cookie ('docmind_session')
// managed entirely by the browser and inaccessible to JavaScript.
// Only display values (username, user_id) are persisted in localStorage.

const USERNAME_KEY = 'docmind_username'
const USER_ID_KEY = 'docmind_user_id'

export const auth = {
  setUser(username: string, userId: string): void {
    if (typeof window === 'undefined') return
    localStorage.setItem(USERNAME_KEY, username)
    localStorage.setItem(USER_ID_KEY,  userId)
  },

  getUsername(): string | null {
    if (typeof window === 'undefined') return null
    return localStorage.getItem(USERNAME_KEY)
  },

  getUserId(): string | null {
    if (typeof window === 'undefined') return null
    return localStorage.getItem(USER_ID_KEY)
  },

  clear(): void {
    if (typeof window === 'undefined') return
    localStorage.removeItem(USERNAME_KEY)
    localStorage.removeItem(USER_ID_KEY)
  },

  isAuthenticated(): boolean {
    return !!this.getUserId()
  },
}

