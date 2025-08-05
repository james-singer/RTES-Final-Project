#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <linux/videodev2.h>
#include <time.h>
#include <syslog.h>

/* ---------------- Config ---------------- */

#define DEVICE          "/dev/video0"
#define WIDTH           320
#define HEIGHT          240
#define BYTES_YUYV      (WIDTH*HEIGHT*2)
#define BYTES_RGB       (WIDTH*HEIGHT*3)

#define NUM_BUFFERS     4
#define QCAP_CAP        32
#define QPROC_CAP       32

#define SKIP_FRAMES     15
#define NUM_TO_PROCESS  2800
#define TOTAL_FRAMES    (SKIP_FRAMES + NUM_TO_PROCESS)

/* Pinning */
#define CAP_CORE   0   // Capture thread
#define RT_CORE    1   // Diff thread
#define SAVE_CORE  2   // Saver thread

#define RT_PRIORITY 90 // Priority for RT core

static volatile unsigned frames_saved = 0;
static volatile bool done = false;




/* -------------- Helpers / error macros -------------- */

#define DIEe(msg) do { perror(msg); exit(EXIT_FAILURE); } while(0)
#define DIEc(msg) do { fprintf(stderr, "%s\n", msg); exit(EXIT_FAILURE); } while(0)
#define CHECK(x)  do { if(!(x)) DIEc(#x " failed"); } while(0)

/* ----------------- Frame & Queues ------------------ */

typedef struct {
    uint64_t idx;
    struct timespec ts;
    uint8_t *yuyv;
    size_t diff_cnt;
} frame_t;

typedef struct {
    frame_t *buf;
    int capacity;
    int head, tail, count;
    pthread_mutex_t m;
    pthread_cond_t not_empty, not_full;
} frame_queue_t;

static inline void fq_init(frame_queue_t *q, int cap){
    q->buf = calloc(cap, sizeof(frame_t));
    q->capacity = cap;
    q->head = q->tail = q->count = 0;
    pthread_mutex_init(&q->m, NULL);
    pthread_cond_init(&q->not_empty, NULL);
    pthread_cond_init(&q->not_full, NULL);
}

static inline void fq_destroy(frame_queue_t *q){
    free(q->buf);
    pthread_mutex_destroy(&q->m);
    pthread_cond_destroy(&q->not_empty);
    pthread_cond_destroy(&q->not_full);
}

static inline void fq_push(frame_queue_t *q, const frame_t *f){
    pthread_mutex_lock(&q->m);
    while(q->count == q->capacity)
        pthread_cond_wait(&q->not_full, &q->m);
    q->buf[q->tail] = *f;
    q->tail = (q->tail + 1) % q->capacity;
    q->count++;
    pthread_cond_signal(&q->not_empty);
    pthread_mutex_unlock(&q->m);
}

static inline frame_t fq_pop(frame_queue_t *q){
    frame_t f;
    pthread_mutex_lock(&q->m);
    while(q->count == 0)
        pthread_cond_wait(&q->not_empty, &q->m);
    f = q->buf[q->head];
    q->head = (q->head + 1) % q->capacity;
    q->count--;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->m);
    return f;
}

/* --------------- Global State ---------------- */

static int fd = -1;
struct v4l2_buffer_desc {
    void *start;
    size_t length;
};
static struct v4l2_buffer_desc v4l2_bufs[NUM_BUFFERS];

static frame_queue_t q_cap_to_diff;
static frame_queue_t q_diff_to_save;

static frame_queue_t q_diff_to_selector;
static frame_queue_t q_selector_to_save;


static volatile unsigned frames_seen = 0;
double elapsed_threshold = 0.08; // Default value
int PIX_DIFF_THRESHOLD = 4;
int THRESHOLD = (WIDTH*HEIGHT/150);
int MAX_SAVED_FRAMES = 181;
pthread_t th_seq;
static void *selector_thread(void *arg);

/* ---------------- RM Sequencer Setup ---------------- */
#include <semaphore.h>
#define NSEC_PER_SEC 1000000000L
sem_t sem_diff, sem_selector;

static int mode_diff_rate = 30;    // 30 Hz for diff
static int mode_save_rate = 1;
static int mode_selector_rate = 30;

static void *sequencer_thread(void *arg) {
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    int tick = 0;
    while (!done) {
        sem_post(&sem_diff);

        if (tick % (mode_diff_rate / mode_selector_rate) == 0) sem_post(&sem_selector);

        next.tv_nsec += NSEC_PER_SEC / mode_diff_rate;
        while (next.tv_nsec >= NSEC_PER_SEC) {
            next.tv_nsec -= NSEC_PER_SEC;
            next.tv_sec++;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        tick++;
    }
    return NULL;
}


/* ---------------- Utility ----------------- */

static void set_thread_affinity_and_sched(pthread_t th, int core, int priority) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    int err = pthread_setaffinity_np(th, sizeof(set), &set);
    if (err) {
        errno = err;
        perror("pthread_setaffinity_np");
    }

    if (priority > 0) {
        struct sched_param sp = { .sched_priority = priority };
        err = pthread_setschedparam(th, SCHED_FIFO, &sp);
        if (err) {
            errno = err;
            perror("pthread_setschedparam (need root)");
        }
    }
}

static void yuyv_to_rgb(const uint8_t *yuyv, uint8_t *rgb){
    for(int i = 0, p = 0; i < BYTES_YUYV; i += 4, p += 6){
        int y0 = yuyv[i], u = yuyv[i+1], y1 = yuyv[i+2], v = yuyv[i+3];
        int c0 = y0 - 16, c1 = y1 - 16, d = u - 128, e = v - 128;
        int r0 = (298 * c0 + 409 * e + 128) >> 8;
        int g0 = (298 * c0 - 100 * d - 208 * e + 128) >> 8;
        int b0 = (298 * c0 + 516 * d + 128) >> 8;
        int r1 = (298 * c1 + 409 * e + 128) >> 8;
        int g1 = (298 * c1 - 100 * d - 208 * e + 128) >> 8;
        int b1 = (298 * c1 + 516 * d + 128) >> 8;
        rgb[p+0] = r0<0?0:r0>255?255:r0;
        rgb[p+1] = g0<0?0:g0>255?255:g0;
        rgb[p+2] = b0<0?0:b0>255?255:b0;
        rgb[p+3] = r1<0?0:r1>255?255:r1;
        rgb[p+4] = g1<0?0:g1>255?255:g1;
        rgb[p+5] = b1<0?0:b1>255?255:b1;
    }
}

static void dump_ppm_timestamp(const char *prefix, struct timespec ts, const uint8_t *rgb){
    char fname[128];
    struct tm tm;
    time_t sec = ts.tv_sec;
    localtime_r(&sec, &tm);
    snprintf(fname, sizeof(fname), "%s%02d-%02d-%02d.%06ld.ppm",
            prefix, tm.tm_hour, tm.tm_min, tm.tm_sec, ts.tv_nsec / 1000);
    FILE *f = fopen(fname, "wb");
    if(!f) return;
    fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
    fwrite(rgb, BYTES_RGB, 1, f);
    fclose(f);
}

/* --------------- Capture Thread (non-RT) --------------- */

static void *capture_thread(void *arg){
    set_thread_affinity_and_sched(pthread_self(), CAP_CORE, 0);
    (void)arg;
    unsigned local_frames = 0;

    while(!done){
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(fd, &fds);

        int r = select(fd+1, &fds, NULL, NULL, NULL);
        if(r <= 0){
            if(errno == EINTR) continue;
            DIEe("select");
        }

        struct v4l2_buffer buf = {
            .type   = V4L2_BUF_TYPE_VIDEO_CAPTURE,
            .memory = V4L2_MEMORY_MMAP
        };

        if(ioctl(fd, VIDIOC_DQBUF, &buf) < 0){
            if(errno == EAGAIN) continue;
            DIEe("VIDIOC_DQBUF");
        }

        ++local_frames;
        ++frames_seen;

        frame_t f = {0};
        clock_gettime(CLOCK_REALTIME, &f.ts); 
        f.idx = local_frames;
        f.yuyv = malloc(BYTES_YUYV);
        memcpy(f.yuyv, v4l2_bufs[buf.index].start, BYTES_YUYV);

        fq_push(&q_cap_to_diff, &f);

        if(ioctl(fd, VIDIOC_QBUF, &buf) < 0)
            DIEe("VIDIOC_QBUF");
    }

    // After the while(!done) loop in capture_thread:
    frame_t poison = { .yuyv = NULL };
    fq_push(&q_cap_to_diff, &poison);
    return NULL;
}

/* --------------- Diff Thread (RT) --------------- */

static void *diff_thread(void *arg) {
    set_thread_affinity_and_sched(pthread_self(), RT_CORE, true);
    (void)arg;
    bool use_negate = arg ? true : false;

    openlog("v4l2_pipeline", LOG_PID | LOG_CONS, LOG_USER);
    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "diff_thread started on RT core @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);

    static uint8_t prev_y[WIDTH * HEIGHT];
    bool have_prev = false;
    struct timespec last_saved = {0};

    while (!done || q_cap_to_diff.count > 0) {
        sem_wait(&sem_diff);
        frame_t f = fq_pop(&q_cap_to_diff);
        if (f.yuyv == NULL) {
            break;
        }

        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_INFO, "diff_thread running: got frame idx=%lu @ %ld.%09ld", f.idx, ts_now.tv_sec, ts_now.tv_nsec);

        size_t diff_cnt = 0;
        const uint8_t *src = f.yuyv;

        for (int i = 0, pix = 0; i < BYTES_YUYV; i += 4) {
            uint8_t y0 = src[i];
            uint8_t y1 = src[i + 2];

            if (have_prev) {
                if (abs((int)y0 - (int)prev_y[pix]) > PIX_DIFF_THRESHOLD) diff_cnt++;
                if (abs((int)y1 - (int)prev_y[pix + 1]) > PIX_DIFF_THRESHOLD) diff_cnt++;
            }

            prev_y[pix]   = y0;
            prev_y[pix+1] = y1;
            pix += 2;
        }
        have_prev = true;
        bool should_free = true;

        if (f.idx > SKIP_FRAMES) {
            f.diff_cnt = diff_cnt;
            fq_push(&q_diff_to_selector, &f);
            should_free = false;  // frame ownership passed to queue
        }

        if (__atomic_load_n(&frames_saved, __ATOMIC_SEQ_CST) >= MAX_SAVED_FRAMES) {
            done = true;
            if (should_free) free(f.yuyv);
            clock_gettime(CLOCK_MONOTONIC, &ts_now);
            syslog(LOG_INFO, "diff_thread yielding (done) @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
            break;
        }

        if (should_free) {
            free(f.yuyv);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_INFO, "diff_thread yielding @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "diff_thread exiting @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    closelog();

    frame_t poison = { .yuyv = NULL };
    fq_push(&q_diff_to_selector, &poison);  // send poison to downstream
    return NULL;
}




// selector_thread: receives frames with high diff from diff_thread, then sends a trigger
static void *selector_thread(void *arg) {
    set_thread_affinity_and_sched(pthread_self(), RT_CORE, 80);
    openlog("v4l2_pipeline", LOG_PID | LOG_CONS, LOG_USER);

    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "selector_thread started on RT core @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);

    struct timespec last_trigger = {0};

    while (!done || q_diff_to_selector.count > 0) {
        sem_wait(&sem_selector);

        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_DEBUG, "selector_thread running @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);

        frame_t f = fq_pop(&q_diff_to_selector);
        if (f.yuyv == NULL) {
            //syslog(LOG_INFO, "selector_thread received poison pill and is exiting.");
            break;
        }

        //syslog(LOG_DEBUG, "selector_thread: processing frame idx=%lu, diff_cnt=%zu", f.idx, f.diff_cnt);

        if (f.diff_cnt >= THRESHOLD) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            double elapsed = (now.tv_sec - last_trigger.tv_sec) +
                             (now.tv_nsec - last_trigger.tv_nsec) / 1e9;

            if (elapsed >= elapsed_threshold) {
                frame_t trigger = { .yuyv = (void *)1 };  // dummy pointer just to avoid NULL
                fq_push(&q_selector_to_save, &trigger);
                last_trigger = now;

                //syslog(LOG_INFO, "selector_thread: triggered save for frame idx=%lu (diff_cnt=%zu)", f.idx, f.diff_cnt);
            } else {
                //syslog(LOG_DEBUG, "selector_thread: frame idx=%lu passed diff but too soon since last trigger (%.3fs)", f.idx, elapsed);
            }
        } else {
            //syslog(LOG_DEBUG, "selector_thread: frame idx=%lu did not pass threshold (diff_cnt=%zu < THRESHOLD=%d)", f.idx, f.diff_cnt, THRESHOLD);
        }

        free(f.yuyv);
        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_INFO, "selector_thread yielding @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    }

    frame_t poison = { .yuyv = NULL };
    fq_push(&q_selector_to_save, &poison);

    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "selector_thread exiting @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    closelog();
    return NULL;
}



//function to negate an RGB frame
static void negate_rgb(uint8_t *rgb, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        rgb[i] = 255 - rgb[i];
    }
}

static void *saver_thread(void *arg) {
    set_thread_affinity_and_sched(pthread_self(), SAVE_CORE, 0);
    bool use_negate = (arg != NULL);

    openlog("v4l2_pipeline", LOG_PID | LOG_CONS, LOG_USER);
    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "saver_thread started on SAVE_CORE @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);

    unsigned saved_count = 0;
    static unsigned last_saved_idx = 0;

    while (!done || q_cap_to_diff.count > 0) {
        fq_pop(&q_selector_to_save);  // selector says: save next frame


        // Wait for a *newer* frame than last time
        frame_t f;
        do {
            f = fq_pop(&q_cap_to_diff);
            if (f.yuyv == NULL) break;
        } while (f.idx <= last_saved_idx);

        if (f.yuyv == NULL) break;
        last_saved_idx = f.idx;

        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_INFO, "saver_thread running: got frame idx=%lu @ %ld.%09ld", f.idx, ts_now.tv_sec, ts_now.tv_nsec);

        uint8_t *rgb = malloc(BYTES_RGB);
        if (!rgb) DIEc("malloc rgb");

        yuyv_to_rgb(f.yuyv, rgb);
        if (use_negate) {
            negate_rgb(rgb, BYTES_RGB);
        }
        if (saved_count == 0) {
            // Skip first frame to avoid potential spin-up artifacts
            free(f.yuyv);
            free(rgb);
            saved_count++;
            continue;
        }
        dump_ppm_timestamp("event_", f.ts, rgb);
        __atomic_add_fetch(&frames_saved, 1, __ATOMIC_SEQ_CST);
        if (frames_saved >= MAX_SAVED_FRAMES) done = true;

        free(f.yuyv);
        free(rgb);
        saved_count++;

        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        syslog(LOG_INFO, "saver_thread yielding after save @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    syslog(LOG_INFO, "saver_thread exiting @ %ld.%09ld", ts_now.tv_sec, ts_now.tv_nsec);
    closelog();

    frame_t poison = { .yuyv = NULL };
    fq_push(&q_cap_to_diff, &poison);
    printf("Saved %u images total.\n", saved_count - 1);
    return NULL;
}





/* --------------- V4L2 setup / teardown --------------- */

static void v4l2_open_setfmt(void){
    fd = open(DEVICE, O_RDWR|O_NONBLOCK);
    if(fd < 0) DIEe("open");

    struct v4l2_format fmt = {0};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = WIDTH;
    fmt.fmt.pix.height = HEIGHT;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if(ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) DIEe("VIDIOC_S_FMT");

    struct v4l2_requestbuffers req = {0};
    req.count  = NUM_BUFFERS;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if(ioctl(fd, VIDIOC_REQBUFS, &req) < 0) DIEe("VIDIOC_REQBUFS");
    if(req.count < NUM_BUFFERS) DIEc("Insufficient MMAP buffers");

    for(unsigned i=0;i<req.count;i++){
        struct v4l2_buffer b = {0};
        b.type   = req.type;
        b.memory = V4L2_MEMORY_MMAP;
        b.index  = i;
        if(ioctl(fd, VIDIOC_QUERYBUF, &b) < 0) DIEe("VIDIOC_QUERYBUF");

        v4l2_bufs[i].length = b.length;
        v4l2_bufs[i].start  = mmap(NULL, b.length, PROT_READ|PROT_WRITE, MAP_SHARED, fd, b.m.offset);
        if(v4l2_bufs[i].start == MAP_FAILED) DIEe("mmap");

        if(ioctl(fd, VIDIOC_QBUF, &b) < 0) DIEe("VIDIOC_QBUF");
    }

    enum v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if(ioctl(fd, VIDIOC_STREAMON, &t) < 0) DIEe("VIDIOC_STREAMON");
}

static void v4l2_close(void){
    enum v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ioctl(fd, VIDIOC_STREAMOFF, &t);
    for(unsigned i=0;i<NUM_BUFFERS;i++){
        if(v4l2_bufs[i].start)
            munmap(v4l2_bufs[i].start, v4l2_bufs[i].length);
    }
    close(fd);
}

/* --------------------- main --------------------- */

int main(int argc, char *argv[]) {
    sem_init(&sem_diff, 0, 0);
    sem_init(&sem_selector, 0, 0);

    bool use_negate = (argc > 2 && strcmp(argv[2], "n") == 0);

    if (argc > 1 && strcmp(argv[1], "t") == 0) {
        PIX_DIFF_THRESHOLD = 3;
        THRESHOLD = (WIDTH * HEIGHT / 200);
        elapsed_threshold = 0.08;
        MAX_SAVED_FRAMES = 1801;
        mode_selector_rate = 10; 
    }else if (strcmp(argv[1], "o") == 0) {
        PIX_DIFF_THRESHOLD = 4;
        THRESHOLD = (WIDTH * HEIGHT / 150);
        elapsed_threshold = 0.09;
        MAX_SAVED_FRAMES = 181;
    }

    CHECK(pthread_create(&th_seq, NULL, sequencer_thread, NULL) == 0);

    fq_init(&q_cap_to_diff, QCAP_CAP);
    fq_init(&q_diff_to_save, QPROC_CAP);
    fq_init(&q_diff_to_selector, QPROC_CAP);
    fq_init(&q_selector_to_save, QPROC_CAP);

    v4l2_open_setfmt();

    pthread_t th_cap, th_diff, th_selector, th_save;
    CHECK(pthread_create(&th_cap, NULL, capture_thread, NULL) == 0);
    CHECK(pthread_create(&th_diff, NULL, diff_thread, use_negate ? (void*)1 : NULL) == 0);
    CHECK(pthread_create(&th_selector, NULL, selector_thread, NULL) == 0);
    CHECK(pthread_create(&th_save, NULL, saver_thread, use_negate ? (void*)1 : NULL) == 0);

    pthread_join(th_cap, NULL);
    pthread_join(th_diff, NULL);
    pthread_join(th_selector, NULL);
    pthread_join(th_save, NULL);
    pthread_join(th_seq, NULL);

    v4l2_close();

    fq_destroy(&q_cap_to_diff);
    fq_destroy(&q_diff_to_save);
    fq_destroy(&q_diff_to_selector);
    fq_destroy(&q_selector_to_save);

    printf("Completed. Total frames seen: %u\n", frames_seen);
    return 0;
} 