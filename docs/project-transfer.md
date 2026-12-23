# Transfer a project between execution modes

In the source app, open **Project**, prepare a project download and download the `.bamfa` file. Alternatively extract `project.bamfa` from a complete results ZIP.

In the destination app, open **Project**, select the file and choose **Open selected project**. Inspect **Results history** without running inference again.

The destination applies its own execution limits to new runs. The project file is not a live synchronisation service. Keep the original archive until the transferred project and its saved runs have been checked. Model edits can make earlier runs stale without deleting them.
