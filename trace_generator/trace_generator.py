import re
import matplotlib.pyplot as plt
from collections import defaultdict

def parse_syslog_trace(filepath):
    pattern_diff_run = re.compile(r'diff_thread running:.*?@ ([\d\.]+)')
    pattern_diff_yield = re.compile(r'diff_thread yielding @ ([\d\.]+)')
    pattern_selector_run = re.compile(r'selector_thread running @ ([\d\.]+)')
    pattern_selector_yield = re.compile(r'selector_thread yielding @ ([\d\.]+)')

    events = []
    raw_times = defaultdict(list)

    with open(filepath, 'r') as f:
        for line in f:
            if match := pattern_diff_run.search(line):
                ts = float(match.group(1))
                raw_times['diff_thread'].append(('running', ts))
                events.append((ts, 'diff_thread'))
            elif match := pattern_diff_yield.search(line):
                ts = float(match.group(1))
                raw_times['diff_thread'].append(('yielding', ts))
                events.append((ts, 'Idle'))
            elif match := pattern_selector_run.search(line):
                ts = float(match.group(1))
                raw_times['selector_thread'].append(('running', ts))
                events.append((ts, 'selector_thread'))
            elif match := pattern_selector_yield.search(line):
                ts = float(match.group(1))
                raw_times['selector_thread'].append(('yielding', ts))
                events.append((ts, 'Idle'))

    return events, {'diff_thread', 'selector_thread'}, raw_times

def plot_trace(events):
    threads = ['diff_thread', 'selector_thread', 'Idle']
    y_positions = {thread: i for i, thread in enumerate(threads)}
    yticks = [y_positions[t] for t in threads]

    times = []
    states = []
    last_state = 'Idle'

    for timestamp, state in events:
        times.append(timestamp)
        states.append(y_positions[last_state])
        times.append(timestamp)
        states.append(y_positions[state])
        last_state = state

    plt.figure(figsize=(18, 3))
    plt.step(times, states, where='post', linewidth=2, color='blue')
    plt.yticks(yticks, threads)
    plt.ylim(min(yticks) - 0.5, max(yticks) + 0.5)
    plt.xlabel("Time (seconds)")
    plt.title("Thread Execution Timeline (diff & selector only)")
    plt.grid(axis='both', linestyle='--', alpha=0.7)

    if times:
        plt.xlim(min(times), max(times))

    plt.tight_layout()
    plt.show()

def compute_wcet(raw_times):
    wcet = {}
    for thread, events in raw_times.items():
        start_time = None
        max_duration = 0.0
        for action, ts in events:
            if action == 'running':
                start_time = ts
            elif action == 'yielding' and start_time is not None:
                duration = ts - start_time
                if duration > max_duration:
                    max_duration = duration
                start_time = None
        wcet[thread] = max_duration
    return wcet

# ---- Usage ----
if __name__ == "__main__":
    filepath = r"C:\Users\17204\Documents\Grad Materials\RTES\JamesSingerExercise1\4e\syslog.txt"
    events, seen_threads, raw_times = parse_syslog_trace(filepath)
    plot_trace(events)

    wcet = compute_wcet(raw_times)
    print("\nWorst-Case Execution Time (in milliseconds):")
    for thread, duration in wcet.items():
        print(f"{thread}: {duration * 1000:.3f} ms")
