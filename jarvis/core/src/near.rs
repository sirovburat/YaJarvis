//! Живой голос рядом или телевизор: по уровням двух каналов Яндекса из maind.
//!
//! `vqe_tap.so` присылает рядом с основным звуком три канала; здесь нужны очищенный vqe_0 и BNR.
//! Из vqe_0 уже вычтен собственный динамик (ответ и музыка), но телевизор там не тише хозяина.
//! BNR ослабляет хозяина на 3–10 дБ, а телевизор на 12–24 дБ: по этой разнице их и различаем.
//! В начале ответа BNR ещё пропускает голос самой колонки. Он громкий, но с vqe_0 не совпадает по форме,
//! поэтому при телевизоре сравниваем не только уровни, но и сами сигналы.
//! Пока говорит телевизор, слово активации и речь для модели берём из BNR, как это делает Алиса.

use std::{
    collections::VecDeque,
    sync::{Mutex, MutexGuard, OnceLock},
    time::{Duration, Instant},
};

const BLOCK: usize = 512;
const BLOCK_MS: usize = 32;
const KEEP: usize = 2_000 / BLOCK_MS;
/// Телевизор помним полминуты: он говорит с паузами, а разговор начинается сразу после слова.
const TV_KEEP: usize = 30_000 / BLOCK_MS;
/// Окно, по которому узнаём начало фразы поверх ответа, и окно спокойного слушания.
const FAST: usize = 6;
const SLOW: usize = 12;
/// Сколько пропускаем после последнего близкого звука: паузы между словами.
const HOLD: usize = 700 / BLOCK_MS;
/// Насколько BNR может быть громче vqe_0: больше — это ещё не вычтенный голос колонки.
const LEAK: f32 = 3.0;
/// Голос рядом с телевизором ищем относительно обычного уровня телевизора в BNR: сам телевизор бывает
/// и вдалеке, и вплотную к колонке, а постоянный порог годится только для одного места.
/// Подобрано на записях двух расстановок (19 минут телевизора, большей частью поверх ответа).
struct Rule {
    /// На сколько BNR громче обычного телевизора, дБ.
    over: f32,
    /// Доля BNR, повторяющая vqe_0, относительно vqe_0, дБ.
    same: f32,
}
const TV_LEVEL: f32 = -76.0;
const TV_RATIO: f32 = -11.0;
/// Постоянный шум (стиральная машина, вытяжка): громче этого почти всё время, пять секунд и дольше.
/// Он ровный и в BNR слабеет меньше телевизора, поэтому по одному отношению уровней его не узнать.
const NOISE_LEVEL: f32 = -72.0;
const NOISE_MIN: usize = 5_000 / BLOCK_MS;
/// Громкий голос рядом с колонкой: живые вызовы при телевизоре шли с −47…−58 дБ.
const LOUD: f32 = -60.0;
/// В BNR голос почти не тише: это точно не телевизор, и громкость нужна меньше. Живой пропуск: −60 дБ, BNR −4.
const CLEAR: f32 = -5.0;
/// В речи за две секунды всегда есть паузы. Если их нет, это шум стал громче (отжим), и обычный уровень
/// поднимаем сразу, не дожидаясь 30 с.
const RISE: usize = 2_000 / BLOCK_MS;
/// Похоже на голос: 51 фраза из 66, 19 ложных. Такой звук слышит модель.
const VOICE: Rule = Rule { over: 3.0, same: -15.0 };
const VOICE_NEED: usize = 10;
const VOICE_SPAN: usize = 14;
/// Колонка молчит и слушает: обрывать нечего, а короткое «да» или тихая фраза пропасть не должны.
/// 31 фраза из 36 вместо 27, при одном шуме открыто 3 % времени.
const LISTEN: Rule = Rule { over: 3.0, same: -13.0 };
const LISTEN_NEED: usize = 6;
const LISTEN_SPAN: usize = 10;
/// Точно голос: 35 фраз из 66, 8 ложных. Обрывает ответ, не дожидаясь модели.
const STRONG: Rule = Rule { over: 7.0, same: -13.0 };
const STRONG_NEED: usize = 8;
const STRONG_SPAN: usize = 10;
/// Фраза продолжается.
const TAIL: Rule = Rule { over: 2.0, same: -17.0 };

/// Звук BNR, который ещё не забрал основной поток: больше трёх блоков — это уже отставание.
const PCM_MAX: usize = 3 * 512;

#[derive(Clone, Copy)]
struct Limits {
    /// Уровень vqe_0 (дБ от полной шкалы), с которого голос перебивает ответ.
    barge: f32,
    /// Насколько BNR может быть тише vqe_0, чтобы звук ещё считался близким.
    ratio: f32,
    /// То же, что `barge`, пока ответ только начался: остаток голоса самой колонки доходит до −67 дБ.
    early: f32,
}

impl Default for Limits {
    fn default() -> Self {
        Self { barge: -70.0, ratio: -10.0, early: -58.0 }
    }
}

const FFT: usize = 512;
const HOP: usize = FFT / 2;
/// Полосы сравнения в номерах гармоник по 31 Гц.
const EDGES: [usize; 17] = [4, 8, 12, 16, 20, 26, 32, 40, 50, 62, 76, 92, 112, 136, 164, 200, 240];
const BANDS: usize = EDGES.len() - 1;
const FRAMES: usize = 8;

/// Насколько BNR повторяет vqe_0 за последние 130 мс.
#[derive(Default)]
struct Match {
    vqe: Vec<f64>,
    bnr: Vec<f64>,
    frames: VecDeque<[[f64; 3]; BANDS]>,
}

impl Match {
    fn push(&mut self, vqe: &[i16], bnr: &[i16]) {
        self.vqe.extend(vqe.iter().map(|&v| f64::from(v)));
        self.bnr.extend(bnr.iter().map(|&v| f64::from(v)));
        while self.vqe.len() >= FFT && self.bnr.len() >= FFT {
            // Два вещественных сигнала одним преобразованием.
            let (mut re, mut im) = (vec![0.0; FFT], vec![0.0; FFT]);
            for i in 0..FFT {
                let w = (std::f64::consts::PI * i as f64 / FFT as f64).sin();
                re[i] = self.vqe[i] * w;
                im[i] = self.bnr[i] * w;
            }
            self.vqe.drain(..HOP);
            self.bnr.drain(..HOP);
            jarvis_dsp::fft(&mut re, &mut im);
            let mut frame = [[0.0; 3]; BANDS];
            for (band, edge) in frame.iter_mut().zip(EDGES.windows(2)) {
                for k in edge[0]..edge[1] {
                    let j = FFT - k;
                    let x = ((re[k] + re[j]) / 2.0, (im[k] - im[j]) / 2.0);
                    let y = ((im[k] + im[j]) / 2.0, (re[j] - re[k]) / 2.0);
                    band[0] += x.0 * x.0 + x.1 * x.1;
                    band[1] += y.0 * y.0 + y.1 * y.1;
                    band[2] += x.0 * y.0 + x.1 * y.1;
                }
            }
            self.frames.push_back(frame);
            if self.frames.len() > FRAMES {
                self.frames.pop_front();
            }
        }
    }

    /// Уровень vqe_0, громкость BNR и его совпадающей части относительно vqe_0, дБ.
    fn levels(&self) -> (f32, f32, f32) {
        let (mut vqe, mut bnr, mut same) = (1e-3, 1e-3, 1e-3);
        for band in 0..BANDS {
            let sum = self.frames.iter().fold([0.0; 3], |a, f| [a[0] + f[band][0], a[1] + f[band][1], a[2] + f[band][2]]);
            vqe += sum[0];
            bnr += sum[1];
            if sum[0] > 0.0 {
                same += (sum[2].max(0.0).powi(2) / sum[0]).min(sum[1]);
            }
        }
        let scale = self.frames.len().max(1) as f64 * (FFT * FFT) as f64 / 4.0;
        (db((vqe / scale) as f32), (10.0 * (bnr / vqe).log10()) as f32, (10.0 * (same / vqe).log10()) as f32)
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
pub(crate) struct Near {
    /// Неполный блок: кадры приходят по 10 мс, а считаем по 32.
    part: (Vec<i16>, Vec<i16>),
    same: Match,
    voice: VecDeque<bool>,
    sure: VecDeque<bool>,
    quiet: VecDeque<bool>,
    /// Уровни vqe_0 и BNR за последние 30 с; из них — обычный уровень телевизора или шума в BNR.
    heard: VecDeque<(f32, f32)>,
    floor: Option<f32>,
    noisy: bool,
    ticks: usize,
    blocks: VecDeque<(f32, f32)>,
    fast: VecDeque<bool>,
    clear: VecDeque<bool>,
    far: VecDeque<bool>,
    limits: Limits,
    hold: usize,
    /// То же при телевизоре: открывает только уверенный близкий голос.
    gate: usize,
    /// То же, пока колонка молчит: хватает и тихой фразы.
    ear: usize,
    pcm: VecDeque<i16>,
    /// Необработанный микрофон: шёпот прошивка из остальных каналов вычищает как шум.
    raw: VecDeque<i16>,
    last: Option<Instant>,
}

fn push_capped<T>(queue: &mut VecDeque<T>, value: T, cap: usize) {
    queue.push_back(value);
    if queue.len() > cap {
        queue.pop_front();
    }
}

fn quantile(mut levels: Vec<f32>, part: f32) -> Option<f32> {
    let at = (levels.len() as f32 * part) as usize;
    (!levels.is_empty()).then(|| *levels.select_nth_unstable_by(at, f32::total_cmp).1)
}

fn hold_open(left: usize, voice: bool, goes_on: bool) -> usize {
    match left {
        _ if voice => HOLD,
        0 => 0,
        left if goes_on => left.max(HOLD / 2),
        left => left - 1,
    }
}

fn db(energy: f32) -> f32 {
    10.0 * (energy.max(0.05) / (32768.0 * 32768.0)).log10()
}

impl Near {
    /// Кадры «vqe_0, BNR, сырой микрофон», как их присылает модуль рядом с Алисой.
    pub(crate) fn hear(&mut self, frames: &[[i16; 3]], now: Instant) {
        self.raw.extend(frames.iter().map(|f| f[2]));
        let extra = self.raw.len().saturating_sub(PCM_MAX);
        self.raw.drain(..extra);
        for f in frames {
            self.part.0.push(f[0]);
            self.part.1.push(f[1]);
            if self.part.0.len() == BLOCK {
                let (vqe, bnr) = std::mem::take(&mut self.part);
                let power = |pcm: &[i16]| pcm.iter().map(|&v| f32::from(v).powi(2)).sum::<f32>() / BLOCK as f32;
                self.push(power(&vqe), power(&bnr), &vqe, &bnr, now);
            }
        }
    }

    fn window(&self, end: usize, len: usize) -> (f32, f32) {
        let from = end.saturating_sub(len);
        let n = (end - from).max(1) as f32;
        let (v, b) = self.blocks.range(from..end).fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
        (db(v / n), db(b / n))
    }

    fn close(&self, (v, b): (f32, f32)) -> bool {
        (self.limits.ratio..LEAK).contains(&(b - v))
    }

    /// Энергии одного блока (средний квадрат отсчёта в единицах s16).
    /// и сам звук каналов.
    fn push(&mut self, vqe: f32, bnr: f32, vqe_pcm: &[i16], bnr_pcm: &[i16], now: Instant) {
        if !vqe.is_finite() || !bnr.is_finite() {
            return;
        }
        if self.last.is_some_and(|t| now.saturating_duration_since(t) > Duration::from_secs(1)) {
            self.blocks.clear();
            self.fast.clear();
            self.clear.clear();
            self.far.clear();
            self.hold = 0;
            self.gate = 0;
            self.pcm.clear();
            self.same.clear();
            self.voice.clear();
            self.sure.clear();
            self.quiet.clear();
            self.ear = 0;
            self.heard.clear();
            self.floor = None;
            self.noisy = false;
        }
        self.last = Some(now);
        self.blocks.push_back((vqe, bnr));
        if self.blocks.len() > KEEP {
            self.blocks.pop_front();
        }
        let end = self.blocks.len();
        let (fast, slow) = (self.window(end, FAST), self.window(end, SLOW));
        self.fast.push_back(fast.0 > self.limits.barge && fast.1 > self.limits.barge - 4.0 && self.close(fast));
        let clear = fast.0 > self.limits.early && self.close(fast);
        push_capped(&mut self.clear, clear, 10);
        if self.fast.len() > 10 {
            self.fast.pop_front();
        }
        self.same.push(vqe_pcm, bnr_pcm);
        let (level, ratio, same) = self.same.levels();
        let bnr = level + ratio;
        push_capped(&mut self.heard, (level, bnr), TV_KEEP);
        if self.ticks.is_multiple_of(8) || self.floor.is_none() {
            self.floor = quantile(self.heard.iter().filter(|h| h.0 > TV_LEVEL).map(|h| h.1).collect(), 0.5);
            if self.heard.len() >= RISE {
                let recent = self.heard.range(self.heard.len() - RISE..).map(|h| h.1).collect();
                self.floor = self.floor.zip(quantile(recent, 0.1)).map(|(usual, now)| usual.max(now));
            }
            // Речь в тихой комнате столько времени подряд не занимает, а паузы ответа колонки тихие.
            self.noisy = self.heard.len() >= NOISE_MIN
                && quantile(self.heard.iter().map(|h| h.0).collect(), 0.3).is_some_and(|quiet| quiet > NOISE_LEVEL);
        }
        self.ticks = self.ticks.wrapping_add(1);
        let floor = self.floor.unwrap_or(f32::INFINITY);
        let fits = |rule: &Rule| level > TV_LEVEL && ratio > TV_RATIO && bnr > floor + rule.over && same > rule.same;
        push_capped(&mut self.voice, fits(&VOICE), VOICE_SPAN);
        push_capped(&mut self.sure, fits(&STRONG), STRONG_SPAN);
        push_capped(&mut self.quiet, fits(&LISTEN), LISTEN_SPAN);
        let goes_on = fits(&TAIL);
        push_capped(&mut self.far, slow.0 > -76.0 && slow.1 - slow.0 < -12.0, TV_KEEP);
        let near = slow.1 > -78.0 && self.close(slow);
        self.hold = if near { HOLD } else { self.hold.saturating_sub(1) };
        self.pcm.extend(bnr_pcm);
        let extra = self.pcm.len().saturating_sub(PCM_MAX);
        self.pcm.drain(..extra);
        self.gate = hold_open(self.gate, self.barge(), goes_on);
        self.ear = hold_open(self.ear, self.barge() || self.quiet.iter().filter(|&&f| f).count() >= LISTEN_NEED, goes_on);
    }

    /// Уровни приходят: на других станциях и с Bluetooth-микрофоном их нет, и всё работает по-старому.
    pub(crate) fn online(&self, now: Instant) -> bool {
        self.last.is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(300))
    }

    /// Столько же BNR, сколько пришло основного канала. None — его нет или он ещё не успел.
    pub(crate) fn take(&mut self, n: usize, now: Instant) -> Option<Vec<i16>> {
        (n > 0 && self.online(now) && self.pcm.len() >= n).then(|| self.pcm.drain(..n).collect())
    }

    /// Микрофон выключен или звук идёт с гарнитуры: BNR не храним.
    pub(crate) fn forget_pcm(&mut self) {
        self.pcm.clear();
        self.raw.clear();
    }

    /// То же, что `take`, но с необработанного микрофона.
    pub(crate) fn take_raw(&mut self, n: usize, now: Instant) -> Option<Vec<i16>> {
        (n > 0 && self.online(now) && self.raw.len() >= n).then(|| self.raw.drain(..n).collect())
    }

    /// Рядом говорит телевизор (за последние 30 с набралось две секунды громкого, но далёкого звука)
    /// или постоянно шумит что-то громкое.
    pub(crate) fn tv(&self) -> bool {
        self.noisy || self.far.iter().filter(|&&f| f).count() * BLOCK_MS >= 2_000
    }

    /// Телевизор или шум звучит почти без пауз. Шёпот прошивка глушит в BNR, как далёкий звук, и по одному
    /// `tv` несколько попыток позвать шёпотом сошли бы за телевизор. Живой телевизор давал 43–100 % времени.
    pub(crate) fn steady_tv(&self) -> bool {
        const ENOUGH: usize = 10_000 / BLOCK_MS;
        self.tv() && 100 * self.heard.iter().filter(|h| h.0 > TV_LEVEL).count() >= 40 * self.heard.len().max(ENOUGH)
    }

    /// Близкий голос сейчас или только что.
    pub(crate) fn open(&self) -> bool {
        if self.tv() { self.gate > 0 } else { self.hold > 0 }
    }

    /// То же, пока колонка молчит: слышно и тихую или короткую фразу.
    pub(crate) fn ear(&self) -> bool {
        self.open() || self.tv() && self.ear > 0
    }

    /// Что-то чуть громче шума, но на голос не похоже: только для журнала.
    pub(crate) fn faint(&self) -> bool {
        self.tv() && !self.ear() && self.quiet.iter().filter(|&&f| f).count() >= LISTEN_NEED / 2
    }

    /// Голос громче остатка самой колонки: ему верим и в первые секунды ответа. При телевизоре так не отличить.
    pub(crate) fn clear_voice(&self) -> bool {
        !self.tv() && self.clear.iter().filter(|&&f| f).count() >= 6
    }

    /// Поверх ответа колонки заговорил человек.
    pub(crate) fn barge(&self) -> bool {
        if self.tv() {
            self.strong() || self.voice.iter().filter(|&&f| f).count() >= VOICE_NEED
        } else {
            self.fast.iter().filter(|&&f| f).count() >= 6
        }
    }

    /// Голос при телевизоре такой ясный, что спутать не с чем: ответ можно оборвать сразу.
    pub(crate) fn strong(&self) -> bool {
        self.tv() && self.sure.iter().filter(|&&f| f).count() >= STRONG_NEED
    }

    /// Самый близкий звук за последние полторы секунды: уровни vqe_0 и BNR.
    pub(crate) fn loudest(&self) -> Option<(f32, f32)> {
        let end = self.blocks.len();
        (end.saturating_sub(1_500 / BLOCK_MS) + FAST..=end)
            .map(|at| self.window(at, FAST))
            .filter(|(v, b)| (-16.0..LEAK).contains(&(b - v)))
            // Телевизор в основном канале бывает громче хозяина, в BNR — почти никогда.
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Насколько близко только что прозвучало имя. У хозяина BNR тише vqe_0 на 2–8 дБ (45 включений),
    /// у телевизора, который включал колонку сам, на 12–15 дБ. Между ними и без уровней — не знаем.
    pub(crate) fn name(&self, now: Instant) -> Option<bool> {
        let (v, b) = self.online(now).then(|| self.loudest())??;
        match b - v {
            ratio if ratio >= -8.5 && v > -72.0 => Some(true),
            ratio if ratio < -10.0 => Some(false),
            _ => None,
        }
    }

    /// Рядом говорят прямо с колонкой. 30.12 у настоящих включений при телевизоре BNR был тише не больше чем
    /// на 7 дБ, а чужие разговоры в комнате включали колонку в основном при −8.
    pub(crate) fn beside(&self, now: Instant) -> bool {
        self.name(now) == Some(true) && self.loudest().is_some_and(|(v, b)| b - v >= -7.5)
    }

    /// Имя прозвучало рядом и громко. Телевизор сбивает уверенность детектора и у такого голоса.
    pub(crate) fn loud_name(&self, now: Instant) -> bool {
        self.beside(now) && self.loudest().is_some_and(|(v, b)| v >= if b - v >= CLEAR { LOUD - 4.0 } else { LOUD })
    }

    /// Для журнала: что было слышно за последние 30 с, пока громче тишины. Только уровни.
    pub(crate) fn around(&self) -> String {
        let loud: Vec<_> = self.heard.iter().filter(|h| h.0 > TV_LEVEL).collect();
        let at = |levels: Vec<f32>| [0.1, 0.5, 0.9].map(|part| format!("{:.0}", quantile(levels.clone(), part).unwrap_or(-99.0))).join("/");
        format!(
            "громкого {} %, уровень {} дБ, BNR относительно него {} дБ, {}",
            100 * loud.len() / self.heard.len().max(1),
            at(loud.iter().map(|h| h.0).collect()),
            at(loud.iter().map(|h| h.1 - h.0).collect()),
            if self.tv() { "считаю телевизором или шумом" } else { "телевизора не замечаю" },
        )
    }

    /// Для журнала: что слышно поверх ответа.
    pub(crate) fn describe(&self) -> String {
        let (v, b) = self.window(self.blocks.len(), FAST);
        format!("{v:.0} дБ, BNR {:+.0} дБ, порог {:.0} дБ{}", b - v, self.limits.barge, if self.tv() { ", телевизор или шум" } else { "" })
    }

    /// Для журнала: уровни там, где прозвучало имя.
    pub(crate) fn describe_name(&self) -> String {
        self.loudest().map_or_else(|| "близкого звука не было".into(), |(v, b)| format!("имя {v:.0} дБ, BNR {:+.0} дБ", b - v))
    }

    /// Слово активации точно сказал хозяин: по нему видно, откуда и как громко он говорит.
    pub(crate) fn calibrate(&mut self) {
        self.limits = Limits::default();
        let Some((v, b)) = self.loudest() else {
            return;
        };
        if v > -76.0 {
            self.limits.barge = (v - 12.0).clamp(-75.0, -68.0);
            self.limits.early = (v - 10.0).clamp(-60.0, -50.0);
            self.limits.ratio = (b - v - 4.0).clamp(-13.0, -10.0);
            log::info!("голос хозяина: {v:.0} дБ, BNR {:+.0} дБ{}", b - v, if self.tv() { ", рядом телевизор или шум" } else { "" });
            log::info!("звук вокруг: {}", self.around());
        }
    }
}

static NEAR: OnceLock<Mutex<Near>> = OnceLock::new();

pub(crate) fn get() -> MutexGuard<'static, Near> {
    NEAR.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn energy(db: f32) -> f32 {
        32768.0 * 32768.0 * 10f32.powf(db / 10.0)
    }

    fn noise(seed: u64, level: f32) -> Vec<i16> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..512)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (((x >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0) * 1.732 * energy(level).sqrt()).round() as i16
            })
            .collect()
    }

    /// Шум с нужной громкостью в обоих каналах; если BNR громче, то в нём посторонний звук (голос самой колонки).
    fn feed(near: &mut Near, now: &mut Instant, ms: usize, vqe: f32, bnr: f32) {
        for i in 0..(ms / BLOCK_MS) as u64 {
            *now += Duration::from_millis(BLOCK_MS as u64);
            near.push(energy(vqe), energy(bnr), &noise(i + 1, vqe), &noise(if bnr > vqe { i + 7_000 } else { i + 1 }, bnr), *now);
        }
    }

    #[test]
    fn quiet_far_owner_interrupts_but_tv_and_own_reply_do_not() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 1_000, -94.0, -95.0);
        assert!(near.online(now) && !near.barge() && !near.open() && !near.tv());
        // начало ответа: BNR ещё слышит саму колонку, vqe_0 уже чистый
        feed(&mut near, &mut now, 3_000, -84.0, -62.0);
        assert!(!near.barge() && !near.open() && !near.tv());
        // телевизор: в vqe_0 не тише хозяина
        feed(&mut near, &mut now, 3_000, -64.0, -82.0);
        assert!(!near.barge() && !near.open() && near.tv());
        // хозяин издалека, около 20 единиц RMS
        // телевизор поверх начала ответа: уровни в каналах близки, но это разные звуки
        for i in 0..40 {
            now += Duration::from_millis(32);
            let (tv, reply) = (noise(i + 1, -64.0), noise(i + 7_000, -66.0));
            near.push(energy(-64.0), energy(-66.0), &tv, &reply, now);
        }
        assert!(!near.barge() && !near.open());
        // в ответе и в речи есть паузы: сплошной звук дольше двух секунд считается шумом
        feed(&mut near, &mut now, 480, -64.0, -82.0);
        feed(&mut near, &mut now, 640, -68.0, -76.0);
        assert!(near.barge() && near.open() && !near.strong(), "чуть громче телевизора: решит модель");
        feed(&mut near, &mut now, 1_200, -64.0, -82.0);
        assert!(!near.barge() && !near.open(), "после фразы снова только телевизор");
        feed(&mut near, &mut now, 640, -54.0, -58.0);
        assert!(near.strong());
    }

    #[test]
    fn loud_tv_next_to_the_speaker_is_not_a_voice() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 5_000, -58.0, -71.0);
        // громкие места телевизора проходят в BNR лучше обычного
        feed(&mut near, &mut now, 1_000, -61.0, -70.0);
        assert!(near.tv() && !near.barge() && !near.open());
        feed(&mut near, &mut now, 640, -55.0, -60.0);
        assert!(near.barge() && near.open() && near.strong());
        feed(&mut near, &mut now, 1_200, -61.0, -70.0);
        assert!(!near.open(), "после фразы модель должна услышать тишину");
    }

    #[test]
    fn own_voice_at_the_start_of_a_reply_is_not_the_owner() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 1_000, -94.0, -95.0);
        feed(&mut near, &mut now, 640, -44.0, -48.0);
        near.calibrate();
        feed(&mut near, &mut now, 1_500, -94.0, -95.0);
        // остаток голоса колонки похож на тихого хозяина
        feed(&mut near, &mut now, 1_000, -65.0, -67.0);
        assert!(near.barge() && !near.clear_voice());
        feed(&mut near, &mut now, 400, -50.0, -54.0);
        assert!(near.clear_voice());
    }

    #[test]
    fn short_phrase_is_heard_while_listening_but_does_not_stop_a_reply() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 6_000, -62.0, -73.0);
        assert!(!near.ear() && !near.faint());
        // короткое тихое «да»
        feed(&mut near, &mut now, 256, -60.0, -67.0);
        assert!(near.ear() && !near.open() && !near.barge() && !near.strong());
        feed(&mut near, &mut now, 1_500, -62.0, -73.0);
        assert!(!near.ear());
    }

    #[test]
    fn steady_noise_is_not_a_voice_but_a_long_speech_in_silence_is() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        // стиральная машина: в BNR тише всего на 11 дБ, на телевизор не похожа
        feed(&mut near, &mut now, 6_000, -62.0, -73.0);
        assert!(near.tv() && !near.barge() && !near.open());
        feed(&mut near, &mut now, 640, -56.0, -59.0);
        near.calibrate();
        assert!(near.barge() && near.open());
        feed(&mut near, &mut now, 3_000, -62.0, -73.0);
        assert!(!near.barge() && !near.open(), "шум не продолжает фразу и не обрывает ответ");
        // отжим: шум резко громче, первые две секунды ещё непонятно, что это
        feed(&mut near, &mut now, 4_000, -52.0, -62.0);
        assert!(near.tv() && !near.barge() && !near.open());
        feed(&mut near, &mut now, 640, -46.0, -50.0);
        assert!(near.barge() && near.open(), "громкий голос слышно и при отжиме");
        // машина выключилась
        feed(&mut near, &mut now, 30_000, -90.0, -94.0);
        assert!(!near.tv());
        for _ in 0..5 {
            feed(&mut near, &mut now, 3_000, -60.0, -64.0);
            feed(&mut near, &mut now, 2_000, -90.0, -94.0);
        }
        feed(&mut near, &mut now, 640, -60.0, -64.0);
        assert!(!near.tv() && near.barge() && near.open());
    }

    #[test]
    fn wake_word_sets_the_limits_for_this_place() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 1_000, -94.0, -95.0);
        feed(&mut near, &mut now, 600, -62.0, -71.0);
        near.calibrate();
        assert!((near.limits.ratio + 13.0).abs() < 0.1 && (near.limits.barge + 74.0).abs() < 0.1);
        // без голоса перед активацией (кнопка) пределы обычные
        feed(&mut near, &mut now, 3_000, -94.0, -95.0);
        near.calibrate();
        assert_eq!((near.limits.barge, near.limits.ratio), (-70.0, -10.0));
    }

    #[test]
    fn bnr_sound_goes_block_by_block_and_never_lags_behind() {
        let (mut near, now) = (Near::default(), Instant::now());
        assert_eq!(near.take(512, now), None);
        for block in 0..5i16 {
            // Блок в 512 отсчётов приходит кадрами по 160.
            for part in [[1000, block, 0]; 512].chunks(160) {
                near.hear(part, now);
            }
        }
        near.hear(&[[0; 3]; 100], now);
        assert_eq!(near.take(512, now), Some(vec![2; 512]), "лишнее отставание отброшено");
        assert!(near.take(512, now + Duration::from_secs(1)).is_none(), "поток прервался");
        near.forget_pcm();
        assert_eq!(near.take(512, now), None);
    }

    #[test]
    fn a_name_from_the_tv_is_told_from_the_owner() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        assert_eq!(near.name(now), None);
        feed(&mut near, &mut now, 3_000, -60.0, -74.0);
        assert_eq!(near.name(now), Some(false));
        feed(&mut near, &mut now, 640, -58.0, -63.0);
        assert_eq!(near.name(now), Some(true));
        assert!(near.loud_name(now));
        assert_eq!(near.name(now + Duration::from_secs(1)), None, "уровни устарели");
        feed(&mut near, &mut now, 2_000, -60.0, -69.0);
        assert_eq!(near.name(now), None);
        feed(&mut near, &mut now, 2_000, -66.0, -69.0);
        assert!(near.name(now) == Some(true) && !near.loud_name(now), "рядом, но тихо");
        assert!(near.around().contains("громкого"));
    }

    #[test]
    fn talk_across_the_room_is_not_beside() {
        for (ratio, beside) in [(-5.0, true), (-7.0, true), (-8.0, false), (-12.0, false)] {
            let (mut near, mut now) = (Near::default(), Instant::now());
            feed(&mut near, &mut now, 20_000, -66.0, -80.0);
            feed(&mut near, &mut now, 700, -55.0, -55.0 + ratio);
            assert_eq!((near.beside(now), near.loud_name(now)), (beside, beside), "{ratio}");
        }
    }

    #[test]
    fn a_few_whispers_are_not_a_tv() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        feed(&mut near, &mut now, 10_000, -92.0, -95.0);
        for _ in 0..5 {
            feed(&mut near, &mut now, 1_000, -68.0, -88.0);
            feed(&mut near, &mut now, 3_000, -92.0, -95.0);
        }
        assert!(near.tv() && !near.steady_tv(), "шёпот в BNR пропадает, как далёкий звук");
        for _ in 0..8 {
            feed(&mut near, &mut now, 2_000, -66.0, -80.0);
            feed(&mut near, &mut now, 1_000, -80.0, -92.0);
        }
        assert!(near.steady_tv());
    }

    #[test]
    fn the_raw_microphone_is_kept_in_step() {
        let (mut near, now) = (Near::default(), Instant::now());
        assert_eq!(near.take_raw(160, now), None);
        near.hear(&[[1, 2, 3]; 512], now);
        assert_eq!(near.take_raw(500, now), Some(vec![3; 500]));
        assert_eq!(near.take_raw(160, now), None, "ещё не успел");
        near.hear(&[[1, 2, 4]; 4_096], now);
        assert_eq!(near.take_raw(PCM_MAX, now), Some(vec![4; PCM_MAX]), "отставание не копим");
        near.hear(&[[1, 2, 4]; 512], now);
        near.forget_pcm();
        assert_eq!(near.take_raw(1, now), None);
    }

    #[test]
    fn stale_or_broken_levels_are_not_used() {
        let (mut near, mut now) = (Near::default(), Instant::now());
        assert!(!near.online(now));
        feed(&mut near, &mut now, 3_000, -64.0, -82.0);
        near.push(f32::NAN, 1.0, &[], &[], now);
        assert!(near.tv() && near.online(now) && !near.online(now + Duration::from_secs(1)));
        now += Duration::from_secs(2);
        near.push(energy(-94.0), energy(-95.0), &[], &[], now);
        assert!(!near.tv(), "после обрыва старые уровни не считаются");
    }

    /// Имя на тех же записях: уверенность детектора в обоих каналах и уровни в этот момент.
    #[test]
    fn wake_replay() {
        use jarvis_dsp::Wake;
        let Some(files) = std::env::var("WAKE_REC").ok().filter(|f| !f.is_empty()) else { return };
        for file in files.split(',') {
            let bytes = std::fs::read(file).unwrap();
            let load = || jarvis_dsp::kws::Kws::load(&crate::wake_profiles::BUILTIN_JARVIS, Box::new(|| 1)).unwrap();
            let (mut near, start, mut main, mut clean) = (Near::default(), Instant::now(), load(), load());
            clean.set_noise_reduction(true);
            let mut best: Option<(usize, f32, f32, f32, f32, bool)> = None;
            for (i, c) in bytes.chunks_exact(8 + 2048).enumerate() {
                let pcm: Vec<i16> = c[8..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                let (bnr, vqe) = pcm.split_at(512);
                let frames: Vec<_> = vqe.iter().zip(bnr).map(|(&v, &b)| [v, b, 0]).collect();
                near.hear(&frames, start + Duration::from_millis((i * BLOCK_MS) as u64));
                main.feed(vqe);
                clean.feed(bnr);
                let (m, b) = (main.last_prob(), clean.last_prob());
                if m.max(b) >= 0.3 && best.is_none_or(|x| m.max(b) > x.1.max(x.2)) {
                    let (v, n) = near.loudest().unwrap_or((-99.0, -199.0));
                    best = Some((i, m, b, v, n - v, near.tv()));
                }
                if let Some((at, m, b, v, r, tv)) = best.filter(|x| i > x.0 + 30) {
                    println!("WAKE {file} {:.1} {m:.2} {b:.2} {v:.0} {r:+.0} {}", (at * BLOCK_MS) as f32 / 1000.0, if tv { "tv" } else { "-" });
                    best = None;
                }
            }
            println!("WAKE {file} end");
        }
    }

    /// Проверка на записях с колонки: NEAR_REC=<файл блоков: два уровня f32, BNR и vqe_0 по 512 отсчётов s16> cargo test near_replay -- --nocapture
    #[test]
    fn near_replay() {
        let Some(files) = std::env::var("NEAR_REC").ok().filter(|f| !f.is_empty()) else { return };
        for file in files.split(',') {
            let bytes = std::fs::read(file).unwrap();
            let (mut near, start) = (Near::default(), Instant::now());
            let wake: Option<usize> = file.rsplit_once('@').and_then(|(_, at)| at.parse().ok());
            let mut out = String::new();
            for (i, c) in bytes.chunks_exact(8 + 2048).enumerate() {
                let pcm: Vec<i16> = c[8..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                let (bnr, vqe) = pcm.split_at(512);
                let frames: Vec<_> = vqe.iter().zip(bnr).map(|(&v, &b)| [v, b, 0]).collect();
                near.hear(&frames, start + Duration::from_millis((i * BLOCK_MS) as u64));
                if wake == Some(i * BLOCK_MS / 100) && wake != Some((i + 1) * BLOCK_MS / 100) {
                    near.calibrate();
                }
                out.push(if near.strong() { 'S' } else if near.barge() { 'B' } else if near.open() { 'o' } else if near.ear() { 'e' } else if near.tv() { 't' } else { '.' });
            }
            println!("REPLAY {file} {out}");
        }
    }
}
