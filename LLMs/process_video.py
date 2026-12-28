# Convert the video to text
    # if not file.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".vob", ".3gp", ".3g2", ".flv", ".f4v")):
import os
import subprocess

video_dir = "LLMs/videos"
audio_dir = "LLMs/audio"

os.makedirs(audio_dir, exist_ok=True)


def get_duration(file_path):
    """Get total video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


for file in os.listdir(video_dir):
    # Skip non-video files
    if not file.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".vob", ".3gp", ".3g2", ".flv", ".f4v")):
        continue

    base_name = os.path.splitext(file)[0]

    # Build output filename
    if "#" in base_name:
        parts = base_name.split("#", 1)
        clean_title = parts[0].strip(" _-")
        tutorial_num = parts[1].split("_")[0].strip()
        output_name = f"{tutorial_num}_{clean_title}.mp3"
    else:
        output_name = f"{base_name}.mp3"

    input_path = os.path.join(video_dir, file)
    output_path = os.path.join(audio_dir, output_name)

    # 1. Check if file already exists
    if os.path.exists(output_path):
        print(f"{output_name} -> Already exists")
        continue

    # 2. Get total duration to calculate percentage
    total_duration = get_duration(input_path)

    # 3. Run ffmpeg with machine-readable progress output
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", input_path,
        "-vn",
        "-q:a", "2",
        "-progress", "pipe:1",  # Send live progress to stdout
        "-nostats",
        output_path,
    ]

    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    for line in process.stdout:
        line = line.strip()
        if line.startswith("out_time_us=") and total_duration > 0:
            time_str = line.split("=")[1]
            if time_str.isdigit():
                current_seconds = int(time_str) / 1_000_000
                percent = min(100.0, (current_seconds / total_duration) * 100)
                print(f"\r{output_name} -> {percent:.1f}%", end="", flush=True)

    process.wait()

    # 4. Print Completed on the same line once finished
    if process.returncode == 0:
        print(f"\r{output_name} -> Completed   ")
    else:
        print(f"\r{output_name} -> Failed!     ")





