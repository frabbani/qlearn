#pragma once

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "mysdl2.h"
#include "vec.h"

using namespace sdl2;

struct GUI {
  static Pixel24 torgb(std::string_view val) {
    if ('#' == val[0]) {
      if (val.size() == 7) {
        return hexToPixel(std::stoul(std::string(val.substr(1)), nullptr, 16));
      }
    }
    return Pixel24();
  }
  static Pixel32 torgba(std::string_view val) {
    if ('#' == val[0]) {
      if (val.size() == 9) {
        return hexToPixel32(
            std::stoul(std::string(val.substr(1)), nullptr, 16));
      }
    }
    return Pixel32();
  }
  static Pixel24 hexToPixel(Uint32 hex) {
    Uint8 r = (hex >> 16) & 0xFF;
    Uint8 g = (hex >> 8) & 0xFF;
    Uint8 b = hex & 0xFF;
    return Pixel24(r, g, b);
  }
  static Pixel32 hexToPixel32(Uint32 hex) {
    Uint8 a = (hex >> 24) & 0xFF;
    Uint8 r = (hex >> 16) & 0xFF;
    Uint8 g = (hex >> 8) & 0xFF;
    Uint8 b = hex & 0xFF;
    return Pixel32(r, g, b, a);
  }

  std::optional<bool> screenshot = std::nullopt;

  struct Image {
    int w, h;
    std::vector<Pixel24> data;
    bool isLoaded() const { return !data.empty() && w > 0 && h > 0; }
    Pixel24 get(int x, int y) const {
      x = std::clamp(x, 0, w - 1);
      y = std::clamp(y, 0, h - 1);
      return data[y * w + x];
    }
    Pixel24& get(int x, int y) {
      x = std::clamp(x, 0, w - 1);
      y = std::clamp(y, 0, h - 1);
      return data[y * w + x];
    }

    Pixel24 sample(Vec2 p) const {
      int x = static_cast<int>(static_cast<int64_t>(p.x * 65536.0) & 0xffff);
      int y = static_cast<int>(static_cast<int64_t>(p.y * 65536.0) & 0xffff);
      x = ((x * w) >> 16);
      y = ((y * h) >> 16);
      return get(static_cast<int>(x), static_cast<int>(y));
    }
  };

  SDL sdl;
  Pixels bg;
  std::map<std::string, std::shared_ptr<sdl2::Bitmap>> images;
  std::map<std::string, std::shared_ptr<sdl2::Font>> fonts;
  int w, h;
  Uint32 dtMs;
  float pixelsPer;  // pixels per unit

  std::vector<Pixel24> fb;
  GUI(int w = 800, int h = 600, Uint32 dtMs = 20, float pixelsPerUnit = 1.0f)
      : w(w), h(h), dtMs(dtMs), pixelsPer(pixelsPerUnit), fb(w * h) {}

  void plot(int x, int y, Uint8 r, Uint8 g, Uint8 b) {
    if (x >= 0 && x < w && y >= 0 && y < h) {
      fb[y * w + x] = Pixel24(r, g, b);
    }
  }

  void plot(int x, int y, const Pixel24& color) {
    if (x >= 0 && x < w && y >= 0 && y < h) {
      fb[y * w + x] = color;
    }
  }

  void clear(const Pixel24& color) {
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        fb[y * w + x] = color;
      }
    }
  }

  Ivec2 sp(Vec2 p) {
    // int x = static_cast<int>(p.x * w) + w / 2;
    // int y = static_cast<int>(p.y * h) + h / 2;
    p = p * pixelsPer;
    int x = static_cast<int>(p.x + 0.5f) + w / 2;
    int y = static_cast<int>(p.y + 0.5f) + h / 2;
    return Ivec2(x, y);
  }

  Vec2 stowp(int x, int y) const {
    // float wx = (x - w / 2) / pixelsPer;
    // float wy = (y - h / 2) / pixelsPer;
    return Vec2(x - w / 2, y - h / 2) / pixelsPer;
  }

  bool imageData(std::string_view image, Image& out, bool invert = true) const {
    out.w = out.h = 0;
    out.data.clear();
    auto it = images.find(std::string(image));
    if (it == images.end()) {
      return false;
    }
    auto& img = it->second;
    out.w = img->width();
    out.h = img->height();
    img->lock();
    int y0 = invert ? out.h - 1 : 0;
    int dy = invert ? -1 : 1;
    out.data.resize(out.w * out.h);
    for (int y = 0; y < out.h; y++) {
      for (int x = 0; x < out.w; x++) {
        if (img->pixels.bpp == 32) {
          Pixel32 pix;
          img->pixels.read32(x, y0, pix);
          out.data[y * out.w + x] = Pixel24(pix.r, pix.g, pix.b);
          continue;
        } else {
          Pixel24 pix;
          img->pixels.read24(x, y0, pix);
          out.data[y * out.w + x] = pix;
          continue;
        }
      }
      y0 += dy;
    }
    img->unlock();
    return true;
  }

  void flip() {
    if (!bg.hasData()) {
      return;
    }
    if (bg.bpp == 24) {
      for (int y = 0; y < h; y++) {
        void* rowWrite = &bg.data[y * bg.p];
        void* rowRead = &fb[(h - y - 1) * w];
        memcpy(rowWrite, rowRead, w * 3);
      }
    } else {
      for (int y = 0; y < h; y++) {
        Pixel32* rowWrite = (Pixel32*)(&bg.data[y * bg.p]);
        Pixel24* rowRead = &fb[(h - y - 1) * w];
        for (int x = 0; x < w; x++) {
          rowWrite[x] = Pixel32(rowRead[x].r, rowRead[x].g, rowRead[x].b, 255);
        }
      }
    }
  }

  void rect(Vec2 c, Vec2 size, Uint8 r, Uint8 g, Uint8 b) {
    Vec2 half = size * 0.5f;
    Ivec2 vtl = sp(c - half);
    Ivec2 vbr = sp(c + half);
    int y0 = vtl.y;
    int y1 = vbr.y;
    int x0 = vtl.x;
    int x1 = vbr.x;
    for (int y = y0; y <= y1; y++) {
      for (int x = x0; x <= x1; x++) {
        plot(x, y, r, g, b);
      }
    }
  }

  void wirerect(Vec2 c, Vec2 size, Uint8 r, Uint8 g, Uint8 b) {
    Vec2 vhalf = size * 0.5f;
    Ivec2 vtl = sp(c - vhalf);
    Ivec2 vbr = sp(c + vhalf);
    int y0 = vtl.y;
    int y1 = vbr.y;
    int x0 = vtl.x;
    int x1 = vbr.x;
    for (int y = y0; y <= y1; y++) {
      plot(x0, y, r, g, b);
      plot(x1, y, r, g, b);
    }
    for (int x = x0; x <= x1; x++) {
      plot(x, y0, r, g, b);
      plot(x, y1, r, g, b);
    }
  }

  void wirerect(Vec2 c, Vec2 size, float rads, Uint8 r, Uint8 g, Uint8 b) {
    float cs = cosf(rads);
    float sn = sinf(rads);
    Vec2 xAxis(cs, sn);
    Vec2 yAxis(-sn, cs);
    Vec2 ps[4];
    Vec2 s = size * 0.5f;
    ps[0] = c - xAxis * s.x - yAxis * s.y;
    ps[1] = c + xAxis * s.x - yAxis * s.y;
    ps[2] = c + xAxis * s.x + yAxis * s.y;
    ps[3] = c - xAxis * s.x + yAxis * s.y;
    line(ps[0], ps[1], r, g, b);
    line(ps[1], ps[2], r, g, b);
    line(ps[2], ps[3], r, g, b);
    line(ps[3], ps[0], r, g, b);
  }

  void loadImage(const std::string& name, std::string_view path) {
    auto img = std::make_shared<sdl2::Bitmap>(path.data());
    if (img) {
      printf("[GUI] Loaded image '%s': %dx%dx%d (file '%s')\n", name.c_str(),
             img->width(), img->height(), img->depth(), path.data());
      images[name] = img;
    }
  }

  void loadFont(const std::string& name, std::string_view path, int size) {
    auto font = std::make_shared<sdl2::Font>(path.data(), size);
    if (font) {
      printf("[GUI] Loaded font '%s' (file '%s', size %d)\n", name.c_str(),
             path.data(), size);
      fonts[name] = font;
    }
  }

  void image(const std::string& name, Vec2 p) {
    auto it = images.find(name);
    if (it != images.end()) {
      auto bmp = it->second;
      if (!bmp) {
        return;
      }
      bmp->lock();
      if (!bmp->pixels.hasData()) {
        return;
      }

      auto v = sp(p);
      int x0 = v.x;
      int x1 = x0 + bmp->pixels.w;
      int y0 = v.y;
      int y1 = y0 + bmp->pixels.h;
      int x = x0 < 0 ? 0 : x0;
      int y = y0 < 0 ? 0 : y0;
      y1 = y1 > h ? h : y1;
      x1 = x1 > w ? w : x1;
      if (bmp->pixels.bpp == 32) {
        for (; y < y1; y++) {
          for (; x < x1; x++) {
            auto pixel = bmp->pixels.get32(x - x0, y - y0);
            if (pixel->a > 0) {
              plot(x, y, pixel->r, pixel->g, pixel->b);
            }
          }
        }
      } else if (bmp->pixels.bpp == 24) {
        for (int y = y0; y < y1; y++) {
          for (int x = x0; x < x1; x++) {
            auto pixel = bmp->pixels.get24(x - x0, y - y0);
            plot(x, y, pixel->r, pixel->g, pixel->b);
          }
        }
      }
      bmp->unlock();
    }
  }

  void text(const std::string& fontName, std::string_view text, Vec2 p,
            Pixel24 color) {
    if (!bg.hasData()) {
      return;
    }
    auto it = fonts.find(fontName);
    if (it != fonts.end()) {
      auto font = it->second;
      if (font) {
        // printf("[GUI] Render text '%s' at (%.2f, %.2f) with font '%s'\n",
        //        text.data(), p.x, p.y, fontName.c_str());
        Ivec2 c = sp(p);
        font->render(bg, c.x, c.y, text, color);
      }
    }
  }

  void line(Vec2 p0, Vec2 p1, Uint8 r, Uint8 g, Uint8 b) {
    if (!bg.hasData()) {
      return;
    }
    Ivec2 v0 = sp(p0);
    Ivec2 v1 = sp(p1);
    int x0 = v0.x;
    int y0 = v0.y;
    int x1 = v1.x;
    int y1 = v1.y;

    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);
    if (dx == 0 && dy == 0) {
      plot(x0, y0, r, g, b);
      return;
    }

    int ds = dy > dx ? dy : dx;
    float sx = (p1.x - p0.x) / static_cast<float>(ds);
    float sy = (p1.y - p0.y) / static_cast<float>(ds);

    int x_fix = x0 << 16;
    int y_fix = y0 << 16;
    int dx_fix = int(sx * 65536.0f);
    int dy_fix = int(sy * 65536.0f);
    for (int i = 0; i <= ds; i++) {
      int x = x_fix >> 16;
      int y = y_fix >> 16;
      plot(x, y, r, g, b);
      x_fix += dx_fix;
      y_fix += dy_fix;
    }
  }

  void point(Vec2 p, int size, Uint8 r, Uint8 g, Uint8 b) {
    float half = float(size / 2);
    half = half < 1.0f ? 1.0f : half;
    Ivec2 vm = sp(p);
    Ivec2 vt = sp(p + Vec2(0.0f, half));
    Ivec2 vb = sp(p - Vec2(0.0f, half));
    Ivec2 vl = sp(p - Vec2(half, 0.0f));
    Ivec2 vr = sp(p + Vec2(half, 0.0f));

    for (int x = vl.x; x <= vr.x; x++) {
      plot(x, vm.y, r, g, b);
    }
    for (int y = vt.y; y <= vb.y; y++) {
      plot(vm.x, y, r, g, b);
    }
    int xl = vl.x;
    int xr = vr.x;
    for (int y = vm.y; y <= vt.y; y++) {
      plot(xl, y, r, g, b);
      plot(xr, y, r, g, b);
      xl++;
      xr--;
    }
    xl = vl.x;
    xr = vr.x;
    for (int y = vm.y; y >= vb.y; y--) {
      plot(xl, y, r, g, b);
      plot(xr, y, r, g, b);
      xl++;
      xr--;
    }
  }

  virtual void init() {}
  virtual void step() {}
  virtual void draw() {}
  virtual void drawLate() {}
  virtual void term() {}

  int run() {
    setbuf(stdout, NULL);

    if (!sdl.init(w, h, false, "Run Boi Run!")) {
      printf("SDL failed...?\n");
      return 0;
    }
    double drawTimeInSecs = 0.0;
    Uint32 drawCount = 0.0;
    double invFreq = 1.0 / sdl.getPerfFreq();
    double stepTimeInSecs = 0.0;
    Uint32 stepCount = 0.0;

    auto start = sdl.getTicks();
    auto last = start;
    init();

    while (true) {
      auto now = sdl.getTicks();
      auto elapsed = now - last;
      if (elapsed >= dtMs) {
        sdl.pump();
        if (sdl.keyDown(SDLK_ESCAPE)) {
          break;
        }
        Uint64 beginCount = sdl.getPerfCounter();
        step();
        stepCount++;
        stepTimeInSecs += (double)(sdl.getPerfCounter() - beginCount) * invFreq;
        last = (now / dtMs) * dtMs;
      }

      bg = sdl.lock();
      if (bg.hasData()) {
        bg.inverted = true;
        Uint64 beginCount = sdl.getPerfCounter();
        draw();
        flip();
        drawLate();
        if (screenshot.has_value()) {
          sdl.takeScreenshot();
          screenshot.reset();
        }
        bg = {nullptr, 0, 0, 0};
        drawCount++;
        drawTimeInSecs += (double)(sdl.getPerfCounter() - beginCount) * invFreq;
      }
      sdl.swap();
    }
    term();
    if (drawCount)
      printf("Average draw time: %f ms\n",
             (float)((drawTimeInSecs * 1e3) / (double)drawCount));
    if (stepCount)
      printf("Average step time: %f ms\n",
             (float)((stepTimeInSecs * 1e3) / (double)stepCount));

    for (auto& pair : images) {
      pair.second.reset();
    }
    for (auto& pair : fonts) {
      pair.second.reset();
    }
    sdl.term();
    return 0;
  }
};