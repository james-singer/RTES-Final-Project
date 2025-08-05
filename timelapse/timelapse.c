#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <opencv2/opencv.hpp>

#define FRAME_RATE 30
#define HOLD_FRAMES 30  // Hold first and last for 1 second (15 FPS)

using namespace cv;

int ends_with_ppm(const char *filename) {
    size_t len = strlen(filename);
    return len > 4 && strcmp(filename + len - 4, ".ppm") == 0;
}

int compare_filenames(const void *a, const void *b) {
    return strcmp(*(const char **)a, *(const char **)b);
}

int main() {
    const char *input_dir = "../new/";
    DIR *dir = opendir(input_dir);
    if (!dir) {
        perror("opendir");
        return 1;
    }

    // Collect all .ppm filenames
    char *files[10000];
    int count = 0;

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (ends_with_ppm(entry->d_name)) {
            files[count] = strdup(entry->d_name);
            count++;
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "No .ppm files found in ../new/\n");
        return 1;
    }

    qsort(files, count, sizeof(char *), compare_filenames);

    // Load first image to get dimensions
    char path[512];
    snprintf(path, sizeof(path), "../new/%s", files[0]);
    Mat first = imread(path);
    if (first.empty()) {
        fprintf(stderr, "Failed to load image: %s\n", path);
        return 1;
    }

    // Initialize video writer
    Size frame_size(first.cols, first.rows);
    VideoWriter writer("timelapse.avi", VideoWriter::fourcc('M','J','P','G'), FRAME_RATE, frame_size);
    if (!writer.isOpened()) {
        fprintf(stderr, "Failed to open VideoWriter.\n");
        return 1;
    }

    // Write first frame HOLD_FRAMES times
    for (int i = 0; i < HOLD_FRAMES; i++)
        writer.write(first);

    // Write middle frames
    for (int i = 1; i < count - 1; i++) {
        snprintf(path, sizeof(path), "../new/%s", files[i]);
        Mat img = imread(path);
        if (!img.empty())
            writer.write(img);
        free(files[i]);
    }

    // Write last frame HOLD_FRAMES times
    snprintf(path, sizeof(path), "../new/%s", files[count - 1]);
    Mat last = imread(path);
    for (int i = 0; i < HOLD_FRAMES; i++)
        writer.write(last);
    free(files[0]);
    free(files[count - 1]);

    writer.release();
    printf("Timelapse saved as timelapse.avi\n");

    return 0;
}
