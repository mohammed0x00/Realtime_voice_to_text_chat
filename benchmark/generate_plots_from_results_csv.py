#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    # ====== INPUTS ======
    csv_path = "results.csv"          # your input CSV
    outdir = "plots"                  # output folder for PNGs + CSV summaries
    os.makedirs(outdir, exist_ok=True)

    # ====== LOAD ======
    df = pd.read_csv(csv_path)

    # Convert *_us columns to *_ms columns (microseconds -> milliseconds)
    us_cols = [c for c in df.columns if c.endswith("_us")]
    for c in us_cols:
        df[c.replace("_us", "_ms")] = pd.to_numeric(df[c], errors="coerce") / 1000.0

    # Columns we plot (based on your file)
    time_cols_ms = [
        "text_to_text_oneway_ms",
        "speech_to_speech_raw_oneway_ms",
        "stt_time_ms",
        "tts_time_ms",
        "speech_to_speech_via_text_ms",
    ]

    # ====== SUMMARY STATS (mean/median/p95/min/max) ======
    def p95(x):
        x = pd.to_numeric(x, errors="coerce").dropna().to_numpy()
        if len(x) == 0:
            return np.nan
        return float(np.percentile(x, 95))

    summary_rows = []
    for c in time_cols_ms:
        x = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy()
        summary_rows.append({
            "metric": c,
            "n": int(len(x)),
            "mean_ms": float(np.mean(x)) if len(x) else np.nan,
            "median_ms": float(np.median(x)) if len(x) else np.nan,
            "p95_ms": float(np.percentile(x, 95)) if len(x) else np.nan,
            "min_ms": float(np.min(x)) if len(x) else np.nan,
            "max_ms": float(np.max(x)) if len(x) else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_ms")
    summary_path = os.path.join(outdir, "summary_stats.csv")
    summary_df.to_csv(summary_path, index=False)

    # ====== PLOT 1: Mean latency bar chart ======
    plt.figure()
    plt.bar(summary_df["metric"], summary_df["mean_ms"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mean latency (ms)")
    plt.title("Mean latency by metric")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "01_mean_latency.png"), dpi=160)
    plt.close()

    # ====== PLOT 2: Boxplot distributions ======
    plt.figure()
    data = [pd.to_numeric(df[c], errors="coerce").dropna().values for c in time_cols_ms]
    plt.boxplot(data, labels=time_cols_ms, showfliers=True)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Latency (ms)")
    plt.title("Latency distributions (boxplot)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "02_boxplot_latency.png"), dpi=160)
    plt.close()

    # ====== PLOT 3: Strategy scatter (raw audio vs via text) ======
    plt.figure()
    plt.scatter(df["speech_to_speech_raw_oneway_ms"], df["speech_to_speech_via_text_ms"])
    plt.xlabel("Send audio as audio (ms)  [speech_to_speech_raw_oneway_ms]")
    plt.ylabel("Send via text (STT + text + TTS) (ms)  [speech_to_speech_via_text_ms]")
    plt.title("Per-sample strategy comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "03_strategy_scatter.png"), dpi=160)
    plt.close()

    # ====== PLOT 4: Delta histogram (via_text - raw) ======
    df["strategy_delta_ms"] = df["speech_to_speech_via_text_ms"] - df["speech_to_speech_raw_oneway_ms"]
    plt.figure()
    plt.hist(pd.to_numeric(df["strategy_delta_ms"], errors="coerce").dropna().values, bins=10)
    plt.xlabel("Delta (via_text - raw) in ms  (negative => via text faster)")
    plt.ylabel("Count")
    plt.title("Strategy delta distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "04_strategy_delta_hist.png"), dpi=160)
    plt.close()

    # ====== PLOT 5: Audio payload bytes vs raw audio latency ======
    plt.figure()
    plt.scatter(df["audio_payload_bytes"], df["speech_to_speech_raw_oneway_ms"])
    plt.xlabel("Audio payload bytes")
    plt.ylabel("Raw audio one-way latency (ms)")
    plt.title("Audio payload size vs raw audio latency")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "05_audio_payload_vs_latency.png"), dpi=160)
    plt.close()

    # ====== PLOT 6: Text payload bytes vs text-to-text latency ======
    plt.figure()
    plt.scatter(df["text_payload_bytes"], df["text_to_text_oneway_ms"])
    plt.xlabel("Text payload bytes")
    plt.ylabel("Text-to-text one-way latency (ms)")
    plt.title("Text payload size vs text latency")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "06_text_payload_vs_latency.png"), dpi=160)
    plt.close()

    # ====== PLOT 7: STT time vs wav size ======
    plt.figure()
    plt.scatter(df["wav_len_bytes"], df["stt_time_ms"])
    plt.xlabel("WAV file size (bytes)")
    plt.ylabel("STT processing time (ms)")
    plt.title("Vosk STT time vs WAV size")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "07_stt_time_vs_wav_size.png"), dpi=160)
    plt.close()

    # ====== PLOT 8: TTS time vs text length ======
    plt.figure()
    plt.scatter(df["ref_text_len_bytes"], df["tts_time_ms"])
    plt.xlabel("Reference text length (bytes)")
    plt.ylabel("TTS processing time (ms)")
    plt.title("Piper TTS time vs text length")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "08_tts_time_vs_text_len.png"), dpi=160)
    plt.close()

    # ====== Extra: per-sample comparison CSV ======
    compare_cols = [
        "sample",
        "audio_payload_bytes",
        "text_payload_bytes",
        "speech_to_speech_raw_oneway_ms",
        "speech_to_speech_via_text_ms",
        "strategy_delta_ms",
        "stt_time_ms",
        "tts_time_ms",
        "text_to_text_oneway_ms",
    ]
    compare = df[compare_cols].copy()
    compare_path = os.path.join(outdir, "per_sample_comparison.csv")
    compare.to_csv(compare_path, index=False)

    print(f"Done. Outputs written to: {outdir}")
    print(f"- {summary_path}")
    print(f"- {compare_path}")
    print("- PNG plots: 01..08")

if __name__ == "__main__":
    main()
