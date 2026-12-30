# Results and Performance Analysis

## 1. Results and Analysis

The system was tested using the actual voice recognition logs and command execution pipeline implemented in this project. For voice command recognition, Whisper was tested on 20 recorded English command audio files (`data/asr_test/`). The system successfully recognized 19 out of 20 tested commands exactly, giving an exact command recognition rate of 95.0% (and a word accuracy of 97.50%).

For task execution, 200 valid test commands from the project's test split (`data/splits/test.csv`) covering Student, Web, Desktop, and Macro workflows were passed through the full command pipeline (text cleaning, command classification, entity extraction, and task execution). The system correctly understood and successfully executed 176 out of 200 tested tasks, giving an overall task success rate of 88.0%. (Destructive Windows actions such as locking the PC, closing apps, and launching external programs were safely simulated during batch testing, while file, note, and date/time operations ran directly.) An additional 5 unsupported commands were also tested to check whether the system rejects out-of-scope requests.

## 2. Summary of Actual Results

| Metric | Tested | Successful / Correct | Failed / Incorrect | Success Rate |
|---|---:|---:|---:|---:|
| Voice Command Recognition (Exact Match) | 20 | 19 | 1 | 95.0% |
| Task Execution (Actionable Commands) | 200 | 176 | 24 | 88.0% |

### Task-Wise Breakdown

| Command Category | Number Tested | Successful | Failed | Success Rate |
|---|---:|---:|---:|---:|
| Student | 48 | 41 | 7 | 85.4% |
| Web | 57 | 52 | 5 | 91.2% |
| Desktop | 55 | 46 | 9 | 83.6% |
| Macro | 40 | 37 | 3 | 92.5% |
| Unknown | 5 | 4 | 1 | 80.0% |

## 3. Graphs and Explanations

### Voice Command Recognition Performance
![Voice Command Recognition Performance](figures/voice_command_performance.png)
This chart shows the voice recognition results across 20 tested audio commands. The system recognized 19 commands completely accurately and misrecognized 1 command (`"go to ai assistant"` was transcribed as `"go to iassistant"`).

### Task Execution Success Rate
![Task Execution Success Rate](figures/task_execution_performance.png)
This chart shows how many of the 200 valid test commands were both correctly understood and executed successfully. Out of 200 tasks, 176 succeeded (88.0%) and 24 failed.

### Task-Wise Performance by Category
![Task-Wise Performance](figures/task_wise_performance.png)
This chart compares the success rate of each command category supported by the assistant: Student, Web, Desktop, Macro workflows, and Unknown (unsupported) commands.

## 4. Error Analysis

Actual errors observed during testing fell into the following types:

- **Incorrect command interpretation:** 12 case(s)
- **Task execution failure:** 12 case(s)
- **Command not recognized:** 1 case(s)
- **Voice command misrecognition:** 1 case(s) (`go to ai assistant` → `go to iassistant`)

Sample observed errors from the test run:

| Category | Command | Expected | Got | Error Type |
|---|---|---|---|---|
| Student | `open my lecture document` | `READ_DOCUMENT` | `OPEN_STUDY_FOLDER` | Incorrect command interpretation |
| Desktop | `end application powerpoint` | `CLOSE_APP` | `CLOSE_APP` | Task execution failure |
| Desktop | `close installed app paint` | `CLOSE_APP` | `CLOSE_APP` | Task execution failure |
| Desktop | `force close word` | `CLOSE_APP` | `CLOSE_APP` | Task execution failure |
| Web | `access google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | Incorrect command interpretation |
| Desktop | `open folder path ~/Desktop` | `OPEN_FILE_OR_DIR` | `OPEN_FILE_OR_DIR` | Task execution failure |
| Web | `navigate to google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | Incorrect command interpretation |
| Macro | `start preparing my submission` | `ASSIGNMENT_WORKFLOW` | `UNKNOWN` | Command not recognized |
| Web | `search for information` | `SEARCH_GOOGLE` | `WEB_SEARCH_INFO` | Incorrect command interpretation |
| Student | `search google for concept of recursion` | `STUDENT_SEARCH_TOPIC` | `SEARCH_GOOGLE` | Incorrect command interpretation |
| Web | `look up on google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | Incorrect command interpretation |
| Unknown | `send an email to bob about lunch` | `UNKNOWN` | `OPEN_GMAIL` | Incorrect command interpretation |

## 5. Conclusion

Overall, the assistant performed well on the tested commands. It achieved a 95.0% exact voice command recognition rate (19/20) and a 88.0% overall task success rate (176/200) across valid Student, Web, Desktop, and Macro workflow commands. Most remaining errors came from missing specific parameters (such as a missing file name for reading a PDF or a missing application/path) and similar-sounding command phrases.
