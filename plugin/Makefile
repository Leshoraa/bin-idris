CXX := g++
CXXFLAGS := -shared -fPIC -O3 -std=c++23 -Wall -Wextra -Wno-unused-parameter $(shell pkg-config --cflags hyprland)
LDFLAGS := -lGLESv2 -lm
TARGET := blackhole.so
INSTALL_DIR := $(HOME)/.local/share/hypr-blackhole

all: $(TARGET)

$(TARGET): blackhole_plugin.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

install: $(TARGET)
	mkdir -p $(INSTALL_DIR)
	cp -f $(TARGET) $(INSTALL_DIR)/$(TARGET)

clean:
	rm -f $(TARGET)
