/** Prefer an English voice installed on the device; null means use the browser default. */
export function pickVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  const english = voices.filter((v) => v.lang.toLowerCase().startsWith("en"));
  return english.find((v) => v.localService) ?? english[0] ?? null;
}

/** Speak unless something is already being spoken. Returns the voice name, or null if silent. */
export function speak(text: string): string | null {
  if (!("speechSynthesis" in window) || window.speechSynthesis.speaking) return null;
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
