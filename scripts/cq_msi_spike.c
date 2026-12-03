// SPDX-License-Identifier: Apache-2.0
// Spike: CQ eventfd + ARC TT_SMC_MSG_SEND_PCIE_MSI (0x17) -> host IRQ wake

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define TENSTORRENT_IOCTL_MAGIC 0xFA
#define TENSTORRENT_IOCTL_CQ_EVENTFD _IO(TENSTORRENT_IOCTL_MAGIC, 20)
#define TENSTORRENT_IOCTL_GET_MSI_MESSAGE _IO(TENSTORRENT_IOCTL_MAGIC, 21)
#define TENSTORRENT_IOCTL_SMC_MSG _IO(TENSTORRENT_IOCTL_MAGIC, 17)
#define TENSTORRENT_CQ_EVENTFD_REGISTER (1 << 0)
#define TENSTORRENT_SMC_MSG_POST (1 << 0)
#define TENSTORRENT_SMC_MSG_POLL (1 << 1)

struct tenstorrent_cq_eventfd {
    unsigned int argsz;
    unsigned int flags;
    int fd;
    unsigned int reserved0;
};

struct tenstorrent_get_msi_message {
    unsigned int argsz;
    unsigned int reserved0;
    unsigned long long msi_addr;
    unsigned int msi_data;
    unsigned int msi_vectors;
};

struct tenstorrent_smc_msg {
    unsigned int argsz;
    unsigned int flags;
    unsigned int queue_index;
    unsigned int reserved0;
    unsigned int message[8];
};

#define TT_SMC_MSG_SEND_PCIE_MSI 0x17

int main(int argc, char** argv) {
    const char* dev_path = argc > 1 ? argv[1] : "/dev/tenstorrent/0";
    int device_fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (device_fd < 0) {
        fprintf(stderr, "open %s: %s\n", dev_path, strerror(errno));
        return 1;
    }

    struct tenstorrent_get_msi_message msi = {.argsz = sizeof(msi)};
    if (ioctl(device_fd, TENSTORRENT_IOCTL_GET_MSI_MESSAGE, &msi) != 0) {
        fprintf(stderr, "GET_MSI_MESSAGE: %s\n", strerror(errno));
        close(device_fd);
        return 1;
    }
    printf("msi_addr=0x%llx msi_data=0x%x vectors=%u\n", msi.msi_addr, msi.msi_data, msi.msi_vectors);

    int efd = eventfd(0, EFD_CLOEXEC);
    if (efd < 0) {
        perror("eventfd");
        close(device_fd);
        return 1;
    }

    struct tenstorrent_cq_eventfd reg = {
        .argsz = sizeof(reg), .flags = TENSTORRENT_CQ_EVENTFD_REGISTER, .fd = efd};
    if (ioctl(device_fd, TENSTORRENT_IOCTL_CQ_EVENTFD, &reg) != 0) {
        fprintf(stderr, "CQ_EVENTFD: %s\n", strerror(errno));
        close(efd);
        close(device_fd);
        return 1;
    }

    struct tenstorrent_smc_msg msg = {.argsz = sizeof(msg), .flags = TENSTORRENT_SMC_MSG_POST, .queue_index = 0};
    msg.message[0] = TT_SMC_MSG_SEND_PCIE_MSI;
    msg.message[1] = 0; /* pcie_inst 0 */
    msg.message[2] = 0; /* vector_id 0 */

    if (ioctl(device_fd, TENSTORRENT_IOCTL_SMC_MSG, &msg) != 0) {
        fprintf(stderr, "SMC_MSG POST: %s\n", strerror(errno));
        close(efd);
        close(device_fd);
        return 1;
    }

    msg.flags = TENSTORRENT_SMC_MSG_POLL;
    for (int i = 0; i < 50; i++) {
        if (ioctl(device_fd, TENSTORRENT_IOCTL_SMC_MSG, &msg) == 0) {
            break;
        }
        if (errno != EAGAIN) {
            fprintf(stderr, "SMC_MSG POLL: %s\n", strerror(errno));
            close(efd);
            close(device_fd);
            return 1;
        }
        usleep(10000);
    }

    struct pollfd pfd = {.fd = efd, .events = POLLIN};
    int pret = poll(&pfd, 1, 2000);
    if (pret <= 0) {
        fprintf(stderr, "eventfd not signaled within 2s (pret=%d)\n", pret);
        close(efd);
        close(device_fd);
        return 1;
    }

    unsigned long long counter = 0;
    read(efd, &counter, sizeof(counter));
    printf("OK: eventfd signaled (counter=%llu)\n", counter);
    close(efd);
    close(device_fd);
    return 0;
}