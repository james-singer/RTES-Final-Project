This folder contains the final project code for real time embedded systems.
The main project is within Synchronome.
To run the main project, point your camera at an analog clock and type:
Make Clean
Make
sudo ./v4l2_pipeline o

Typing o after the file as the first command line arg make it run in 1 Hz mode.
To run it in negative mode (saves negatives of the frames), type n after o
To run it in 10 Hz mode, type t instead of o.

Checker was a helper to see if the t mode ran correctly, timelapse creates a timelapse video of the frames that were generated, trace creates a trace of the programs execution, and timestamp_analyzer creates a graph of the periodicity of the timestamps.