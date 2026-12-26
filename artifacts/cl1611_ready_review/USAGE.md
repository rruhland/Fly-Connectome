# Review SO-101 Ready drops offline

This reader uses saved numeric files only. It has no camera, serial port, device or launcher interface. It never changes an arm profile on disk. No network or repository checkout is needed. Keep local logs and reports private.

Unpack the ZIP and open a terminal in the folder containing `review.py`. Use a Python 3.10 or newer environment with NumPy installed. On Windows, use the Python executable from the existing Ready environment if it has NumPy.

```sh
python -B review.py example
python -B review.py example --html
```

These three simulated examples have synthetic timing and limits. The first two have an unacknowledged terminal frame. The last has a constructed timing interruption. Expect two learned movements, then one interrupted record. To save the HTML for viewing, direct standard output to a new file. In a Windows command prompt or POSIX shell use the following command with an unused output name. In Windows PowerShell use `| Out-File -Encoding utf8 report.html` instead of `>`.

```sh
python -B review.py example --html > report.html
```

For a local review, substitute the path to one folder of non-demo Ready v3 JSON records. The original Ready writer places these in `runs/ready/drops`. Use files from one arm, one cadence and one continuous host clock. The reader opens every JSON file in filename order. If the folder mixes sessions, copy the relevant records to a separate folder, preserving names and contents. It starts from the same public pitch prior each run and updates in memory from completed movements only.

```sh
python -B review.py "path/to/one/session"
```

The table shows which comparisons can be made on the recorded movement. Read the column notes below it. A missing position ends side support even with a visible wrist ball. A held or unchanged command does not establish a stationary paddle. Interrupted attempts can show their earlier comparisons but teach no lesson. Limits and pitch counts are comparison conventions. These reports cannot grant Ready, check physical safety, confirm a hit, identify a missed release or say how a changed action would have affected the next observation.
