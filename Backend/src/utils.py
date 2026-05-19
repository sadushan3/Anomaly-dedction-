from datetime import datetime
import traceback


def log(message):
    text = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    print(text, flush=True)

    with open("debug_log.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")


def log_error(error):
    log("ERROR OCCURRED")
    log(str(error))
    traceback.print_exc()

    with open("debug_log.txt", "a", encoding="utf-8") as f:
        f.write("\nFULL TRACEBACK:\n")
        f.write(traceback.format_exc())


def save_csv(df, path, name="CSV file"):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    log(f"{name} saved successfully")
    log(f"Saved path: {path}")
    log(f"{name} shape: {df.shape}")