#include <stdio.h>
#include <stdlib.h>
#include <dirent.h>
#include <string.h>

#define MAX_FILES 10000
#define FOLDER_PATH "/home/james/Desktop/project/new/"
#define FILENAME_PREFIX "event_"

typedef struct {
    int hour, minute, second, millisecond;
    char name[256];
} Timestamp;

int compare_timestamps(const void *a, const void *b) {
    const Timestamp *t1 = a;
    const Timestamp *t2 = b;

    int t1_total = t1->hour * 3600000 + t1->minute * 60000 + t1->second * 1000 + t1->millisecond;
    int t2_total = t2->hour * 3600000 + t2->minute * 60000 + t2->second * 1000 + t2->millisecond;

    return t1_total - t2_total;
}

int main() {
    DIR *dir;
    struct dirent *entry;
    Timestamp times[MAX_FILES];
    int count = 0;

    dir = opendir(FOLDER_PATH);
    if (!dir) {
        perror("opendir");
        return 1;
    }

    while ((entry = readdir(dir)) != NULL) {
        if (strncmp(entry->d_name, FILENAME_PREFIX, strlen(FILENAME_PREFIX)) != 0)
            continue;

        Timestamp t;
        if (sscanf(entry->d_name, "event_%d-%d-%d.%d", &t.hour, &t.minute, &t.second, &t.millisecond) == 4) {
            strcpy(t.name, entry->d_name);
            times[count++] = t;
        }
    }
    closedir(dir);

    if (count == 0) {
        printf("No files found.\n");
        return 0;
    }

    qsort(times, count, sizeof(Timestamp), compare_timestamps);

    int gaps = 0;
    int same_tenth = 0;
    for (int i = 1; i < count; i++) {
        int t1_ms = times[i-1].hour*3600000 + times[i-1].minute*60000 + times[i-1].second*1000 + times[i-1].millisecond;
        int t2_ms = times[i].hour*3600000 + times[i].minute*60000 + times[i].second*1000 + times[i].millisecond;

        int diff = t2_ms - t1_ms;
        if (diff > 100) {
            printf("Gap: %s -> %s (%.3f seconds)\n", times[i-1].name, times[i].name, diff / 1000.0);
            gaps++;
        }

        int t1_tenth = t1_ms / 100;
        int t2_tenth = t2_ms / 100;
        if (t1_tenth == t2_tenth) {
            printf("Same tenth of a second: %s and %s\n", times[i-1].name, times[i].name);
            same_tenth++;
        }
    }

    printf("\nTotal frames: %d\n", count);
    printf("Number of gaps > 100ms: %d\n", gaps);
    printf("Number of frame pairs within same tenth of a second: %d\n", same_tenth);

    return 0;
}
