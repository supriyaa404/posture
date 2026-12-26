export const SETTLE_MS = 1500;
export const REPEAT_MS = 8000;

/**
 * Decides when an on-screen instruction is also said aloud: only after it has
 * stayed the same for a moment, and then repeated only occasionally.
 */
export class Announcer {
  private message = "";
  private since = 0;
  private saidAt: number | null = null;

  next(message: string, now: number, busy = false): string | null {
    if (message !== this.message) {
      this.message = message;
      this.since = now;
      this.saidAt = null;
    }
    if (!message || busy || now - this.since < SETTLE_MS) return null;
    if (this.saidAt !== null && now - this.saidAt < REPEAT_MS) return null;
    this.saidAt = now;
    return message;
  }
}
