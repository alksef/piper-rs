use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem;
use std::path::PathBuf;
use std::ptr;
use std::sync::OnceLock;

const PIPER_ESPEAKNG_DATA_DIRECTORY: &str = "PIPER_ESPEAKNG_DATA_DIRECTORY";
const ESPEAKNG_DATA_DIR_NAME: &str = "espeak-ng-data";

#[derive(Debug, Clone)]
pub struct ESpeakError(pub String);

impl std::error::Error for ESpeakError {}

impl std::fmt::Display for ESpeakError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "eSpeak-ng error: {}", self.0)
    }
}

pub type ESpeakResult<T> = Result<T, ESpeakError>;

static ESPEAK_INIT: OnceLock<ESpeakResult<()>> = OnceLock::new();

/// Serializes every native eSpeak call, process-wide.
///
/// `ESPEAK_INIT` only guards one-time initialization. The espeak-ng C library
/// keeps global mutable state (current voice, text decoder, phoneme output
/// buffers), so `espeak_SetVoiceByName` and
/// `espeak_TextToPhonemesWithTerminator` must not run concurrently —
/// unsynchronized calls crash the process (access violation under the
/// parallel test harness). The whole public entry point — initialization,
/// voice selection, the clause loop and the native CStr copies — executes
/// under this mutex, and the guard never outlives the synchronous call. A
/// poisoned mutex (a panic while another thread held the native state) is
/// reported as an error instead of risking native state corruption.
static ESPEAK_CALL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn init_espeak() -> ESpeakResult<()> {
    let data_dir = locate_espeak_data();
    // Keep the CString alive until after Initialize returns.
    let path_cstr = data_dir
        .as_ref()
        .and_then(|p| CString::new(p.to_string_lossy().as_ref()).ok());
    let path_ptr = path_cstr.as_ref().map_or(ptr::null(), |c| c.as_ptr());

    let sample_rate = unsafe {
        espeak_rs_sys::espeak_Initialize(
            espeak_rs_sys::espeak_AUDIO_OUTPUT_AUDIO_OUTPUT_RETRIEVAL,
            0,
            path_ptr,
            espeak_rs_sys::espeakINITIALIZE_DONT_EXIT as i32,
        )
    };

    if sample_rate <= 0 {
        Err(ESpeakError(format!(
            "Failed to initialize eSpeak-ng (code {sample_rate}). \
            Try setting `{PIPER_ESPEAKNG_DATA_DIRECTORY}` to the directory containing `{ESPEAKNG_DATA_DIR_NAME}`."
        )))
    } else {
        Ok(())
    }
}

fn locate_espeak_data() -> Option<PathBuf> {
    // 1. Environment variable
    if let Ok(dir) = env::var(PIPER_ESPEAKNG_DATA_DIRECTORY) {
        let p = PathBuf::from(dir);
        if p.join(ESPEAKNG_DATA_DIR_NAME).exists() {
            return Some(p);
        }
    }
    // 2. Current working directory
    if let Ok(cwd) = env::current_dir() {
        if cwd.join(ESPEAKNG_DATA_DIR_NAME).exists() {
            return Some(cwd);
        }
    }
    // 3. Directory of the current executable
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join(ESPEAKNG_DATA_DIR_NAME).exists() {
                return Some(dir.to_path_buf());
            }
        }
    }
    None
}

/// Strip inline language-switch markers of the form `(xx)` that espeak inserts
/// when the text contains words from a different language than the active voice.
fn strip_lang_switches(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth: usize = 0;
    for c in s.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

// ── Native clause terminators ──
//
// `espeak_TextToPhonemesWithTerminator` reports how the clause it just
// phonemized was terminated. The flag values below mirror espeak-ng's
// internal `src/libespeak-ng/translate.h` of the vendored espeak-ng inside
// `espeak-rs-sys`, pinned to the exact submodule commit
// 724808c5a83f9ef95fdd0db886ba7ba537ff224a. These are internal library
// flags pinned to that commit — not a documented, stable public ABI — so
// they must be re-checked whenever the submodule commit changes; the sys
// crate exposes only the function, not these `#define`s.

const CLAUSE_PAUSE_MASK: i32 = 0x0000_0FFF; // pause (x 10 mS)
const CLAUSE_INTONATION_TYPE: i32 = 0x0000_7000;
const CLAUSE_TYPE_MASK: i32 = 0x000F_0000;
const CLAUSE_TYPE_EOF: i32 = 0x0001_0000;
const CLAUSE_TYPE_CLAUSE: i32 = 0x0004_0000;
const CLAUSE_TYPE_SENTENCE: i32 = 0x0008_0000;

const CLAUSE_INTONATION_FULL_STOP: i32 = 0x0000_0000;
const CLAUSE_INTONATION_COMMA: i32 = 0x0000_1000;
const CLAUSE_INTONATION_QUESTION: i32 = 0x0000_2000;
const CLAUSE_INTONATION_EXCLAMATION: i32 = 0x0000_3000;
const CLAUSE_INTONATION_NONE: i32 = 0x0000_4000;

/// Punctuation that terminated the current clause, restored from the native
/// terminator flags.
///
/// espeak-ng consumes the clause punctuation and reports it through the
/// terminator out-parameter instead of including it in the phoneme string
/// (verified at runtime: the `espeak_TextToPhonemes` output for RU/EN contains
/// no `.` `?` `!` at all). Piper models are trained on phonemized text that
/// retains clause punctuation, so it is re-attached after the clause
/// phonemes. The mapping mirrors ReadClause's terminator constants:
///
/// | terminator                                                 | char |
/// |------------------------------------------------------------|------|
/// | `CLAUSE_QUESTION` (question intonation)                    | `?`  |
/// | `CLAUSE_EXCLAMATION` (exclamation intonation)              | `!`  |
/// | `CLAUSE_PERIOD` (pause 40) / `CLAUSE_PARAGRAPH` (pause 70) | `.`  |
/// | `CLAUSE_COLON` (pause 30, clause, full-stop intonation)    | `:`  |
/// | `CLAUSE_SEMICOLON` (pause 30, comma intonation; also       | `;`  |
/// | ellipsis and extended dash)                                |      |
/// | `CLAUSE_COMMA` (pause 20) / `CLAUSE_SHORTCOMMA` (pause 4)  | `,`  |
/// | `CLAUSE_EOF` (end of input, nothing written)               | none |
/// | `CLAUSE_SHORTFALL` (pause 4, clause, full-stop intonation) | none |
/// | `CLAUSE_NONE` / `CLAUSE_VOICE` (intonation none)           | none |
fn terminator_punctuation(terminator: i32) -> Option<char> {
    let clause_type = terminator & CLAUSE_TYPE_MASK;
    // `CLAUSE_EOF` combines `CLAUSE_TYPE_SENTENCE | CLAUSE_TYPE_EOF`, so test
    // the EOF bit itself, not equality with the lone `CLAUSE_TYPE_EOF` value.
    if clause_type & CLAUSE_TYPE_EOF != 0 {
        // The input simply ended; no punctuation character was consumed,
        // regardless of any intonation bits riding along.
        return None;
    }
    match terminator & CLAUSE_INTONATION_TYPE {
        CLAUSE_INTONATION_QUESTION => Some('?'),
        CLAUSE_INTONATION_EXCLAMATION => Some('!'),
        CLAUSE_INTONATION_COMMA => {
            // Comma intonation with pause 30 is `CLAUSE_SEMICOLON` (also
            // returned for an ellipsis or an extended dash); lower pauses are
            // `CLAUSE_COMMA` (20) / `CLAUSE_SHORTCOMMA` (4).
            if (terminator & CLAUSE_PAUSE_MASK) == 30 {
                Some(';')
            } else {
                Some(',')
            }
        }
        CLAUSE_INTONATION_FULL_STOP => {
            if clause_type == CLAUSE_TYPE_SENTENCE {
                // `CLAUSE_PERIOD` (pause 40) or `CLAUSE_PARAGRAPH` (pause 70).
                Some('.')
            } else if clause_type == CLAUSE_TYPE_CLAUSE && (terminator & CLAUSE_PAUSE_MASK) == 30 {
                // `CLAUSE_COLON`.
                Some(':')
            } else {
                // `CLAUSE_SHORTFALL`: a soft break without a punctuation
                // character in the source.
                None
            }
        }
        CLAUSE_INTONATION_NONE => None, // `CLAUSE_NONE` / `CLAUSE_VOICE`.
        _ => None,                      // Undefined intonation bits.
    }
}

/// Convert `text` to IPA phonemes using the given espeak-ng voice/language.
///
/// `espeak_TextToPhonemesWithTerminator` returns one clause at a time
/// (advancing an internal pointer through the input) together with the
/// terminator flags that ended the clause. A sentence boundary is whatever
/// espeak-ng marks with `CLAUSE_TYPE_SENTENCE` (`.`, `?`, `!`, paragraph
/// separators and end of input); sub-clauses (comma, semicolon, colon, …) stay
/// inside the current sentence. This function accumulates sub-clauses and
/// emits one `String` per sentence.
///
/// The consumed clause punctuation is restored from the terminator flags and
/// appended to the phoneme text (`.`, `,`, `?`, `!`, `;`, `:`), because
/// espeak-ng no longer includes it in the phoneme output and piper models are
/// trained on phonemized text that retains it. The restored punctuation is
/// followed by a space when the sentence continues.
///
/// Inline language-switch markers (`(en)`, `(ar)`, …) are always stripped.
pub fn text_to_phonemes(
    text: &str,
    language: &str,
    phoneme_separator: Option<char>,
) -> ESpeakResult<Vec<String>> {
    // Hold the call lock for the whole synchronous call: initialization,
    // voice selection, the clause loop and the CStr copies all touch global
    // native state (see `ESPEAK_CALL_LOCK`).
    let _call_guard = ESPEAK_CALL_LOCK
        .lock()
        .map_err(|_| ESpeakError("eSpeak call mutex poisoned".into()))?;

    // Ensure the library is initialised exactly once.
    ESPEAK_INIT
        .get_or_init(init_espeak)
        .as_ref()
        .map_err(|e| e.clone())?;

    let lang_cstr = CString::new(language)
        .map_err(|_| ESpeakError("Language name contains a null byte".into()))?;
    let set_voice = unsafe { espeak_rs_sys::espeak_SetVoiceByName(lang_cstr.as_ptr()) };
    if set_voice != espeak_rs_sys::espeak_ERROR_EE_OK {
        return Err(ESpeakError(format!("Failed to set voice: `{language}`")));
    }

    let phoneme_mode = match phoneme_separator {
        Some(c) => ((c as u32) << 8) | espeak_rs_sys::espeakINITIALIZE_PHONEME_IPA,
        None => espeak_rs_sys::espeakINITIALIZE_PHONEME_IPA,
    } as i32;

    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();

    for line in text.lines() {
        let text_cstr =
            CString::new(line).map_err(|_| ESpeakError("Text contains a null byte".into()))?;

        // espeak advances this pointer clause by clause, setting it to null when done.
        let mut text_ptr: *const c_char = text_cstr.as_ptr();
        let mut terminator: i32 = 0;

        while !text_ptr.is_null() {
            let clause = unsafe {
                let res = espeak_rs_sys::espeak_TextToPhonemesWithTerminator(
                    &mut text_ptr as *mut *const c_char as *mut *const c_void,
                    espeak_rs_sys::espeakCHARS_UTF8 as i32,
                    phoneme_mode,
                    &mut terminator,
                );
                if res.is_null() {
                    continue;
                }
                CStr::from_ptr(res).to_string_lossy().into_owned()
            };

            let clause = strip_lang_switches(&clause);
            if clause.is_empty() {
                continue;
            }

            // Restore the punctuation that ended this clause (see
            // `terminator_punctuation`): espeak-ng consumed it, and the model
            // was trained to see it. A space follows when the sentence
            // continues, mirroring the word spacing of phonemized training
            // text.
            if let Some(punct) = terminator_punctuation(terminator) {
                current.push_str(clause.trim_end());
                current.push(punct);
                current.push(' ');
            } else {
                current.push_str(&clause);
            }

            // Sentence boundaries come from the native flag, not from
            // guessing punctuation inside the phoneme string: commas,
            // colons, semicolons and other sub-clause breaks stay inside the
            // current sentence.
            if terminator & CLAUSE_TYPE_SENTENCE != 0 {
                let sentence = mem::take(&mut current);
                sentences.push(sentence.trim_end().to_string());
            }
        }

        // Flush any trailing content that didn't end with sentence punctuation.
        if !current.is_empty() {
            let sentence = mem::take(&mut current);
            sentences.push(sentence.trim_end().to_string());
        }
    }

    Ok(sentences)
}

// ==============================

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT_ALICE: &str =
        "Who are you? said the Caterpillar. Replied Alice , rather shyly, I hardly know, sir!";

    #[test]
    fn test_basic_en() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("test", "en-US", None)?.join("");
        assert_eq!(phonemes, "tˈɛst");
        Ok(())
    }

    #[test]
    fn test_it_splits_sentences() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes(TEXT_ALICE, "en-US", None)?;
        assert_eq!(phonemes.len(), 3);
        Ok(())
    }

    #[test]
    fn test_it_adds_phoneme_separator() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("test", "en-US", Some('_'))?.join("");
        assert_eq!(phonemes, "t_ˈɛ_s_t");
        Ok(())
    }

    #[test]
    fn test_it_preserves_clause_breakers() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes(TEXT_ALICE, "en-US", None)?.join("");
        for c in ['.', ',', '?', '!'] {
            assert!(phonemes.contains(c), "Clause breaker `{c}` not preserved");
        }
        Ok(())
    }

    #[test]
    fn test_arabic() -> ESpeakResult<()> {
        // The exact Arabic phoneme text depends on the installed espeak-ng
        // data (the Arabic lexicon differs between native data builds), so a
        // verbatim snapshot would tie this test to one binary data version.
        // The assertion stays structural: a single element, phonemized
        // content, no language-switch markers and no invented sentence
        // punctuation at end of input.
        let phonemes = text_to_phonemes("مَرْحَبَاً بِكَ أَيُّهَا الْرَّجُلْ", "ar", None)?;
        assert_eq!(
            phonemes.len(),
            1,
            "unpunctuated input must stay one element"
        );
        let joined = phonemes.join("");
        assert!(!joined.is_empty(), "phonemization must produce content");
        assert!(!joined.contains("(ar)"));
        assert!(
            !joined.contains('.'),
            "end of input must not add a period: {joined}"
        );
        Ok(())
    }

    #[test]
    fn test_lang_switch_markers_stripped() -> ESpeakResult<()> {
        // Mixed-language text: espeak inserts (en)/(ar) markers; we always strip them.
        let phonemes = text_to_phonemes("Hello معناها مرحباً", "ar", None)?.join("");
        assert!(!phonemes.contains("(en)"));
        assert!(!phonemes.contains("(ar)"));
        Ok(())
    }

    #[test]
    fn test_line_splitting() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("Hello\nThere\nAnd\nWelcome", "en-US", None)?;
        assert_eq!(phonemes.len(), 4);
        Ok(())
    }

    // ── Sentence boundaries and punctuation restoration (ru/en) ──

    #[test]
    fn test_ru_sentences_split_and_punctuation_restored() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("Первое предложение. Второе предложение.", "ru", None)?;
        assert_eq!(
            phonemes.len(),
            2,
            "each period-ended sentence is one element"
        );
        assert!(
            phonemes[0].ends_with('.'),
            "restored period: {:?}",
            phonemes[0]
        );
        assert!(
            phonemes[1].ends_with('.'),
            "restored period: {:?}",
            phonemes[1]
        );
        Ok(())
    }

    #[test]
    fn test_ru_comma_clause_stays_inside_sentence() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("Привет, как дела?", "ru", None)?;
        assert_eq!(
            phonemes.len(),
            1,
            "a comma is a sub-clause break, not a sentence boundary"
        );
        let joined = phonemes.join("");
        assert!(joined.ends_with('?'), "restored question mark: {joined}");
        assert!(joined.contains(','), "restored comma: {joined}");
        Ok(())
    }

    #[test]
    fn test_ru_three_sentence_paragraph() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes(
            "Сегодня утром я открыла окно. На улице было прохладно. Я решила немного прогуляться.",
            "ru",
            None,
        )?;
        assert_eq!(phonemes.len(), 3);
        for sentence in &phonemes {
            assert!(sentence.ends_with('.'), "restored period: {sentence}");
        }
        Ok(())
    }

    #[test]
    fn test_en_sentences_split() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("First sentence. Second sentence.", "en-US", None)?;
        assert_eq!(phonemes.len(), 2);
        assert!(
            phonemes[0].ends_with('.'),
            "restored period: {:?}",
            phonemes[0]
        );
        assert!(
            phonemes[1].ends_with('.'),
            "restored period: {:?}",
            phonemes[1]
        );
        Ok(())
    }

    #[test]
    fn test_no_punctuation_is_invented_at_end_of_input() -> ESpeakResult<()> {
        let phonemes = text_to_phonemes("hello world", "en", None)?;
        assert_eq!(phonemes.len(), 1);
        assert!(
            !phonemes[0].contains('.'),
            "end of input must not add a period: {:?}",
            phonemes[0]
        );
        Ok(())
    }

    /// Pure mapping regression over the pinned native terminator flags
    /// (translate.h values of the vendored espeak-ng revision): sentence
    /// punctuation is restored, extra flags ride along, EOF and soft breaks
    /// invent nothing.
    #[test]
    fn terminator_flags_map_to_restored_punctuation() {
        // Extra ReadClause flags documented in translate.h.
        const OPTIONAL_SPACE_AFTER: i32 = 0x0000_8000;
        const SPEAK_PUNCTUATION_NAME: i32 = 0x0020_0000;
        const DOT_AFTER_LAST_WORD: i32 = 0x0040_0000;
        const CLAUSE_TYPE_NONE: i32 = 0x0000_0000;

        let period = 40 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_SENTENCE;
        let eof = period | CLAUSE_TYPE_EOF;
        let paragraph = 70 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_SENTENCE;
        let question = 40 | CLAUSE_INTONATION_QUESTION | CLAUSE_TYPE_SENTENCE;
        let exclamation = 45 | CLAUSE_INTONATION_EXCLAMATION | CLAUSE_TYPE_SENTENCE;
        let comma = 20 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE;
        let short_comma = 4 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE;
        let semicolon = 30 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE;
        let colon = 30 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_CLAUSE;
        let short_fall = 4 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_CLAUSE;
        let none = CLAUSE_INTONATION_NONE | CLAUSE_TYPE_NONE;

        assert_eq!(terminator_punctuation(period), Some('.'));
        assert_eq!(
            terminator_punctuation(period | OPTIONAL_SPACE_AFTER),
            Some('.'),
            "extra space flag must keep the restored punctuation"
        );
        assert_eq!(
            terminator_punctuation(period | DOT_AFTER_LAST_WORD),
            Some('.'),
            "abbreviation-style dot-after-last-word still maps to '.'"
        );
        assert_eq!(
            terminator_punctuation(eof),
            None,
            "CLAUSE_EOF must not invent punctuation"
        );
        assert_eq!(
            terminator_punctuation(question | CLAUSE_TYPE_EOF),
            None,
            "the EOF bit suppresses punctuation regardless of intonation"
        );
        assert_eq!(terminator_punctuation(paragraph), Some('.'));
        assert_eq!(terminator_punctuation(question), Some('?'));
        assert_eq!(terminator_punctuation(exclamation), Some('!'));
        assert_eq!(terminator_punctuation(comma), Some(','));
        assert_eq!(terminator_punctuation(short_comma), Some(','));
        assert_eq!(terminator_punctuation(semicolon), Some(';'));
        assert_eq!(
            terminator_punctuation(semicolon | SPEAK_PUNCTUATION_NAME),
            Some(';'),
            "ellipsis returns a semicolon-class terminator"
        );
        assert_eq!(terminator_punctuation(colon), Some(':'));
        assert_eq!(
            terminator_punctuation(short_fall),
            None,
            "a soft break without a punctuation character restores nothing"
        );
        assert_eq!(terminator_punctuation(none), None);
        assert_eq!(terminator_punctuation(0), None);
    }

    /// The native eSpeak state is process-global: concurrent calls from
    /// several threads must be serialized by the wrapper. This regression
    /// covers voice switching under load — unsynchronized native access
    /// crashed the process (access violation) instead of failing a test
    /// assertion.
    #[test]
    fn test_concurrent_ru_en_calls_are_serialized() -> ESpeakResult<()> {
        let ru = "Первое предложение. Второе предложение.";
        let en = "First sentence. Second sentence.";

        let handles: Vec<_> = (0..8)
            .map(|round| {
                let (text, language) = if round % 2 == 0 {
                    (ru, "ru")
                } else {
                    (en, "en-US")
                };
                std::thread::spawn(move || {
                    let sentences = text_to_phonemes(text, language, None)
                        .expect("concurrent phonemization must succeed");
                    assert_eq!(
                        sentences.len(),
                        2,
                        "voice {language} round {round} must keep both sentences"
                    );
                    assert!(
                        sentences.iter().all(|s| s.trim_end().ends_with('.')),
                        "voice {language} round {round}: punctuation must stay per sentence: {sentences:?}"
                    );
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("worker thread must not panic");
        }
        Ok(())
    }
}
