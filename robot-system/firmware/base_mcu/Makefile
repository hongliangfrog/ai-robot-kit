# 主机上编译协议自测（下位机工程把 base_protocol.c / base_controller.c 加入 MCU 工程，实现 base_hal.h）
CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror

test: test_protocol
	./test_protocol

test_protocol: test_protocol.c base_protocol.c base_protocol.h
	$(CC) $(CFLAGS) -o $@ test_protocol.c base_protocol.c

# 语法 / 警告检查主逻辑（用桩实现 HAL，不链接）
check: base_controller.c base_protocol.c
	$(CC) $(CFLAGS) -fsyntax-only base_controller.c base_protocol.c
	$(CC) $(CFLAGS) -DBASE_KIN_OMNI3 -fsyntax-only base_controller.c

clean:
	rm -f test_protocol

.PHONY: test check clean
