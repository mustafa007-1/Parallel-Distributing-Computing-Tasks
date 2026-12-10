#!/usr/bin/env bash
# Lab 1 - Task 1: 50 distinct Linux commands, each with a one-line description.
# Everything runs inside a throwaway folder (nothing outside it is changed).
# Interactive programs (top, htop, nano, vim, less) are run in a non-interactive
# form so the script can run unattended; the journal screenshots show the
# interactive versions.

SANDBOX=$(mktemp -d "${TMPDIR:-/tmp}/pdc_lab1.XXXXXX")
trap 'rm -rf "$SANDBOX"' EXIT
cd "$SANDBOX" || exit 1
mkdir -p Downloads folder
printf "Mustafa Waheed is my name\n" > Downloads/notes.txt   # written with nano in the lab
printf "apple\nbanana\nbanana\ncherry\napple\n" > file.txt
printf "apple\nbanana\nkiwi\n" > file1.txt
printf "apple\nmango\nkiwi\n" > file2.txt
printf "ERROR disk full\nINFO started\n" > folder/app.log

N=0
run() {   # run "<command>" "<description>"
    N=$((N + 1))
    printf '\n%2d. $ %s\n    -> %s\n' "$N" "$1" "$2"
    bash -c "$1" 2>&1 | head -n 12
}

run "ls"                          "Lists the contents (files and folders) of the current directory."
cd Downloads
run "cd Downloads && pwd"         "Changes your current directory."
run "pwd"                         "Prints the working directory (shows your exact current path)."
run "free -h"                     "Shows total, used and free memory (RAM and swap)."
run "df -h /"                     "Shows disk space usage of the root filesystem in human-readable units."
run "top -b -n 1 | head -n 5"     "Monitors CPU load and processes (one snapshot of top)."
run "mkdir ellab"                 "Creates the workspace directory."
cd ellab
run "touch text.txt"              "Creates an empty file."
run "rm text.txt"                 "Removes the file."
cp ../notes.txt notes.txt
run "mv notes.txt old_notes.txt"  "Renames a file."
run "nano --version | head -n 1 || echo 'nano not installed'" \
                                  "Opens a file in nano (interactive; version shown here)."
run "cat old_notes.txt"           "Reads your notes from the terminal."
cd "$SANDBOX"
run "ls -la"                      "Lists all files, including hidden ones, with permissions."
run "mkdir -p a/b/c && ls -R a"   "Creates nested directories in one step (-p)."
run "touch file3.txt && ls file3.txt" "Creates an empty file or updates its timestamps."
run "cp file.txt backup.txt && ls backup.txt" "Copies a file."
run "cp -r folder/ backup_folder/ && ls backup_folder" "Recursively copies a folder and all its contents."
run "mv backup.txt new_name.txt && ls new_name.txt" "Renames or moves a file or directory."
run "rm new_name.txt && echo removed" "Removes a file."
run "rm -rf backup_folder/ && echo removed" "Forcefully removes a directory and its contents."
run "ln -s file.txt link_name && ls -l link_name" "Creates a symbolic link (shortcut)."
run "find . -name '*.log'"        "Searches for files by name within a path."
run "tree 2>/dev/null || find . -maxdepth 2 | sort" "Displays the directory contents as a tree."
run "cat file.txt"                "Displays the full contents of a file."
run "less -FX file.txt"           "Views a file with scrolling (exits at once for short files)."
run "head -n 2 file.txt"          "Prints the first lines of a file."
run "tail -n 2 file.txt"          "Prints the last lines of a file."
run "echo 'hello world' > hello.txt && cat hello.txt" "Writes text into a file with echo and > redirection."
run "vim --version 2>/dev/null | head -n 1 || echo 'vim not installed'" "Standard modal terminal text editor."
run "wc -l file.txt"              "Counts the lines in a file."
run "grep -rn 'ERROR' ."          "Searches recursively for text, printing line numbers."
run "sort file.txt"               "Sorts lines alphabetically."
run "sort file.txt | uniq -c"     "Counts occurrences of adjacent duplicate lines (after sorting)."
run "awk '{print \$1}' folder/app.log" "Prints a specific column (the first one here)."
run "sed -i 's/apple/APPLE/g' file1.txt && cat file1.txt" "Finds and replaces text inside a file."
run "diff file1.txt file2.txt"    "Compares two files line by line."
run "uname -a"                    "Prints kernel version, architecture and system details."
run "uptime"                      "Shows how long the system has been running and the load averages."
run "nproc"                       "Prints the number of CPU cores available."
run "htop --version 2>/dev/null || echo 'htop not installed (sudo apt install htop)'" \
                                  "Interactive, colour-coded process viewer."
run "lscpu | head -n 8"           "Shows CPU architecture details (model, cores, threads)."
run "du -sh *"                    "Shows the disk space used by each file and folder here."
run "printenv HOME SHELL PATH | cut -c1-60" "Prints the values of chosen environment variables."
run "lsof -i :8080 || echo 'nothing listening on port 8080'" "Lists processes using port 8080."
run "dmesg -T 2>&1 | tail -n 5"   "Shows the last kernel ring-buffer messages (may need sudo)."
run "whoami"                      "Prints the current user name."
run "date"                        "Prints the current date and time."
run "ps aux | head -n 5"          "Lists running processes."
run "chmod +x file.txt && ls -l file.txt" "Changes file permissions (adds execute)."
run "tar -czf archive.tar.gz file.txt file2.txt && tar -tzf archive.tar.gz" \
                                  "Creates a compressed archive and lists its contents."

printf '\nCommands executed: %d\n' "$N"
