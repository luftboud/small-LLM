# Recording the web demo

Install the runtime environment and prepare the checkpoint pair you want to show. The [app guide](../app/README.md) lists the local paths and the extra package required for the quantization tab.

From the repository root, start the server and open [localhost:8000](http://127.0.0.1:8000).

```bash
source .venv/bin/activate
python app/server.py
```

Open a method tab, submit a prompt, and capture the comparison. To embed a screenshot in the root README, save it to `results/demo/demo.png` and add the image reference after saving the file.

```markdown
![Zero Cycles model comparison](results/demo/demo.png)
```
