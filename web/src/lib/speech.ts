/** Prefer an English voice installed on the device; null means use the browser default. */
export function pickVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  const english = voices.filter((v) => v.lang.toLowerCase().startsWith("en"));
  return english.find((v) => v.localService) ?? english[0] ?? null;
}

export function isSpeaking(): boolean {
  return "speechSynthesis" in window && window.speechSynthesis.speaking;
}

/** Speak unless something is already being spoken. Returns the voice name, or null if silent. */
export function speak(text: string, interrupt = false): string | null {
  if (!("speechSynthesis" in window)) return null;
  if (interrupt) window.speechSynthesis.cancel();
  else if (window.speechSynthesis.speaking) return null;
  const utterance = new SpeechSynthesisUtterance(text);
  const voice = pickVoice(window.speechSynthesis.getVoices());
  if (voice) utterance.voice = voice;
  utterance.lang = voice?.lang ?? "en-US";
  window.speechSynthesis.speak(utterance);
  return voice?.name ?? "browser default";
}

export function cancelSpeech(): void {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}
