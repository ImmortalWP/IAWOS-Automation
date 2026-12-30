# Results and Performance Analysis

## 1. Results and Analysis

The system was tested using the actual voice recognition logs and command execution pipeline implemented in this project. For voice command recognition, Whisper was tested on 20 recorded English command audio files (`data/asr_test/`). The system successfully recognized 19 out of 20 tested commands exactly, giving an exact command recognition rate of 95.0% (and a word accuracy of 97.50%).

For task execution, 200 valid test commands from the project's test split (`data/splits/test.csv`) covering Student, Web, Desktop, and Macro workflows were passed through the full command pipeline (text cleaning, command classification, entity extraction, and task execution). The system correctly understood and successfully executed 136 out of 200 tested tasks, giving an overall task success rate of 68.0%. (Destructive Windows actions such as locking the PC, closing apps, and launching external programs were safely simulated during batch testing, while file, note, and date/time operations ran directly.) An additional 5 unsupported commands were also tested to check whether the system rejects out-of-scope requests.

## 2. Summary of Actual Results

| Metric | Tested | Successful / Correct | Failed / Incorrect | Success Rate |
|---|---:|---:|---:|---:|
| Voice Command Recognition (Exact Match) | 20 | 19 | 1 | 95.0% |
| Task Execution (Actionable Commands) | 200 | 136 | 64 | 68.0% |

### Task-Wise Breakdown

| Command Category | Number Tested | Successful | Failed | Success Rate |
|---|---:|---:|---:|---:|
| Student | 48 | 34 | 14 | 70.8% |
| Web | 57 | 44 | 13 | 77.2% |
| Desktop | 55 | 26 | 29 | 47.3% |
| Macro | 40 | 32 | 8 | 80.0% |
| Unknown | 5 | 5 | 0 | 100.0% |

## 3. Graphs and Explanations

### Voice Command Recognition Performance
![Voice Command Recognition Performance](figures/voice_command_performance.png)
This chart shows the voice recognition results across 20 tested audio commands. The system recognized 19 commands completely accurately and misrecognized 1 command (`"go to ai assistant"` was transcribed as `"go to iassistant"`).

### Task Execution Success Rate
![Task Execution Success Rate](figures/task_execution_performance.png)
This chart shows how many of the 200 valid test commands were both correctly understood and executed successfully. Out of 200 tasks, 136 succeeded (68.0%) and 64 failed.

### Task-Wise Performance by Category
![Task-Wise Performance](figures/task_wise_performance.png)
This chart compares the success rate of each command category supported by the assistant: Student, Web, Desktop, Macro workflows, and Unknown (unsupported) commands.

## 4. Error Analysis

Actual errors observed during testing fell into the following types:

- **Command not recognized:** 23 case(s)
- **Task execution failure:** 23 case(s)
- **Incorrect command interpretation:** 18 case(s)
- **Voice command misrecognition:** 1 case(s) (`go to ai assistant` → `go to iassistant`)

Sample observed errors from the test run:

| Category | Command | Expected | Got | Error Type |
|---|---|---|---|---|
| Desktop | `launch spotify` | `OPEN_APP` | `UNKNOWN` | Command not recognized |
| Desktop | `build a new txt file` | `CREATE_TEXT_FILE` | `CREATE_TEXT_FILE` | Task execution failure |
| Web | `give me summarized search results for jwt auth` | `SEARCH_AND_SUMMARIZE` | `UNKNOWN` | Command not recognized |
| Desktop | `create directory called reports` | `CREATE_FOLDER` | `CREATE_FOLDER` | Task execution failure |
| Student | `open my lecture document` | `READ_DOCUMENT` | `UNKNOWN` | Command not recognized |
| Desktop | `open videos folder` | `OPEN_FILE_EXPLORER` | `UNKNOWN` | Command not recognized |
| Desktop | `create text file notes.txt` | `CREATE_TEXT_FILE` | `CREATE_TEXT_FILE` | Task execution failure |
| Desktop | `end application powerpoint` | `CLOSE_APP` | `UNKNOWN` | Command not recognized |
| Desktop | `create a directory named thesis` | `CREATE_FOLDER` | `CREATE_FOLDER` | Task execution failure |
| Desktop | `open my computer` | `OPEN_FILE_EXPLORER` | `UNKNOWN` | Command not recognized |
| Desktop | `open downloads folder` | `OPEN_FILE_EXPLORER` | `OPEN_DOWNLOADS` | Incorrect command interpretation |
| Student | `open youtube tutorials for operating systems` | `STUDENT_EDU_YOUTUBE` | `OPEN_YOUTUBE` | Incorrect command interpretation |

## 5. Conclusion

Overall, the assistant performed well on the tested commands. It achieved a 95.0% exact voice command recognition rate (19/20) and a 68.0% overall task success rate (136/200) across valid Student, Web, Desktop, and Macro workflow commands. Most remaining errors came from missing specific parameters (such as a missing file name for reading a PDF or a missing application/path) and similar-sounding command phrases.
