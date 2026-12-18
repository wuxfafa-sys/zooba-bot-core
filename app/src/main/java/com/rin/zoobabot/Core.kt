package com.rin.zoobabot

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import java.io.FileOutputStream
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

object Config {
    // All values are uncalibrated defaults
    const val MATCH_THRESHOLD = 0.80
    const val LOOP_DELAY_MS = 600L
    const val LOBBY_COOLDOWN_MS = 4000L
    const val RESULTS_COOLDOWN_MS = 3000L
    const val STUCK_REPORT_MS = 30000L
    const val MOVE_MS = 1200L
    const val FIRE_MS = 900L
    const val TAP_MS = 60L
    const val JOYSTICK_RADIUS_FRAC = 0.06f
    const val MAX_TURN_RAD = 1.2f
    const val SCREENSHOT_TIMEOUT_MS = 5000L
    const val MIN_TEMPLATE_PX = 24

    // Images the user selects on screen (stored as PNG in app files)
    val TEMPLATE_NAMES = listOf("lobby_play", "match_hud", "results_continue", "popup_close")

    // Screen points the user taps (stored as fractions 0..1 of the screen)
    val POINT_NAMES = listOf("joystick_center", "fire_button")

    val LABELS = mapOf(
        "lobby_play" to "Jouer (lobby)",
        "match_hud" to "HUD en partie",
        "results_continue" to "Continuer (fin)",
        "popup_close" to "Fermer popup",
        "joystick_center" to "Joystick",
        "fire_button" to "Bouton tir"
    )
}

/** Pure math. Screen space: origin top-left, x right, y down, pixels. Heading in radians from +x toward +y. */
object Gameplay {
    const val TAU = 6.2831855f

    fun clamp(v: Float, lo: Float, hi: Float): Float = max(lo, min(hi, v))

    fun nextHeading(rng: Random, previous: Float, maxTurn: Float): Float {
        val turn = (rng.nextFloat() * 2f - 1f) * maxTurn
        var h = (previous + turn) % TAU
        if (h < 0f) h += TAU
        return h
    }

    fun denormalize(nx: Float, ny: Float, w: Int, h: Int): Pair<Float, Float> =
        Pair(clamp(nx, 0f, 1f) * (w - 1), clamp(ny, 0f, 1f) * (h - 1))

    fun joystickEndpoint(cx: Float, cy: Float, radius: Float, heading: Float, w: Int, h: Int): Pair<Float, Float> {
        val x = cx + radius * cos(heading)
        val y = cy + radius * sin(heading)
        return Pair(clamp(x, 0f, (w - 1).toFloat()), clamp(y, 0f, (h - 1).toFloat()))
    }
}

class GrayImage(val w: Int, val h: Int, val px: IntArray)

/** x, y are the center of the match in full-resolution screen pixels. */
data class Hit(val name: String, val score: Float, val x: Int, val y: Int)

class Template(val name: String, val gray: GrayImage) {
    private val cache = arrayOfNulls<DoubleArray>(3)

    /** Returns [count, sum, sumOfSquares] of the template sampled every `stride` pixels (stride 1 or 2). */
    fun stats(stride: Int): DoubleArray {
        cache[stride]?.let { return it }
        var n = 0.0
        var s = 0.0
        var ss = 0.0
        var ty = 0
        while (ty < gray.h) {
            var tx = 0
            while (tx < gray.w) {
                val v = gray.px[ty * gray.w + tx].toDouble()
                n += 1.0
                s += v
                ss += v * v
                tx += stride
            }
            ty += stride
        }
        val r = doubleArrayOf(n, s, ss)
        cache[stride] = r
        return r
    }
}

object Vision {
    const val SCALE = 4

    fun toGray(bmp: Bitmap): GrayImage {
        val w = bmp.width
        val h = bmp.height
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val gw = w / SCALE
        val gh = h / SCALE
        val out = IntArray(gw * gh)
        for (gy in 0 until gh) {
            for (gx in 0 until gw) {
                var sum = 0
                for (dy in 0 until SCALE) {
                    val row = (gy * SCALE + dy) * w + gx * SCALE
                    for (dx in 0 until SCALE) {
                        val p = pixels[row + dx]
                        sum += (((p shr 16) and 0xFF) * 77 + ((p shr 8) and 0xFF) * 151 + (p and 0xFF) * 28) shr 8
                    }
                }
                out[gy * gw + gx] = sum / (SCALE * SCALE)
            }
        }
        return GrayImage(gw, gh, out)
    }

    private fun ncc(img: GrayImage, t: Template, ox: Int, oy: Int, stride: Int): Double {
        val tg = t.gray
        val st = t.stats(stride)
        val n = st[0]
        val sumT = st[1]
        val sumTT = st[2]
        var sI = 0.0
        var sII = 0.0
        var sIT = 0.0
        var ty = 0
        while (ty < tg.h) {
            val irow = (oy + ty) * img.w + ox
            val trow = ty * tg.w
            var tx = 0
            while (tx < tg.w) {
                val iv = img.px[irow + tx].toDouble()
                val tv = tg.px[trow + tx].toDouble()
                sI += iv
                sII += iv * iv
                sIT += iv * tv
                tx += stride
            }
            ty += stride
        }
        val varT = sumTT - sumT * sumT / n
        val varI = sII - sI * sI / n
        if (varT < 1e-3 || varI < 1e-3) return -1.0
        return (sIT - sI * sumT / n) / sqrt(varT * varI)
    }

    /** Normalized cross-correlation, coarse pass (stride 2) then exact refinement around the best position. */
    fun find(img: GrayImage, t: Template, threshold: Double): Hit? {
        val tg = t.gray
        if (tg.w < 4 || tg.h < 4 || tg.w > img.w || tg.h > img.h) return null
        val s1 = t.stats(1)
        if (s1[2] - s1[1] * s1[1] / s1[0] < 1e-3) return null
        val maxX = img.w - tg.w
        val maxY = img.h - tg.h
        var best = -2.0
        var bx = 0
        var by = 0
        var y = 0
        while (y <= maxY) {
            var x = 0
            while (x <= maxX) {
                val s = ncc(img, t, x, y, 2)
                if (s > best) {
                    best = s
                    bx = x
                    by = y
                }
                x += 2
            }
            y += 2
        }
        var refined = -2.0
        var rx = bx
        var ry = by
        for (yy in max(0, by - 2)..min(maxY, by + 2)) {
            for (xx in max(0, bx - 2)..min(maxX, bx + 2)) {
                val s = ncc(img, t, xx, yy, 1)
                if (s > refined) {
                    refined = s
                    rx = xx
                    ry = yy
                }
            }
        }
        if (!refined.isFinite() || refined < threshold) return null
        return Hit(
            t.name,
            refined.toFloat(),
            (rx + tg.w / 2) * SCALE + SCALE / 2,
            (ry + tg.h / 2) * SCALE + SCALE / 2
        )
    }
}

class Calibration(ctx: Context) {
    private val prefs = ctx.getSharedPreferences("zooba_calibration", Context.MODE_PRIVATE)
    private val dir = File(ctx.filesDir, "templates")

    fun screenSize(): Pair<Int, Int>? {
        val w = prefs.getInt("sw", 0)
        val h = prefs.getInt("sh", 0)
        return if (w > 0 && h > 0) Pair(w, h) else null
    }

    /** Records the screen size; clears everything if it differs from the stored one. Returns true if cleared. */
    fun ensureScreen(w: Int, h: Int): Boolean {
        val current = screenSize()
        var cleared = false
        if (current != null && current != Pair(w, h)) {
            clear()
            cleared = true
        }
        prefs.edit().putInt("sw", w).putInt("sh", h).apply()
        return cleared
    }

    /** Null means unset, which is different from a real 0.0. */
    fun point(name: String): Pair<Float, Float>? {
        if (!prefs.contains("px_$name") || !prefs.contains("py_$name")) return null
        return Pair(prefs.getFloat("px_$name", 0f), prefs.getFloat("py_$name", 0f))
    }

    fun setPoint(name: String, nx: Float, ny: Float) {
        prefs.edit().putFloat("px_$name", nx).putFloat("py_$name", ny).apply()
    }

    fun saveTemplate(name: String, bmp: Bitmap): Boolean {
        return try {
            dir.mkdirs()
            FileOutputStream(File(dir, "$name.png")).use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
        } catch (e: Exception) {
            false
        }
    }

    fun loadTemplate(name: String): Bitmap? {
        val f = File(dir, "$name.png")
        if (!f.exists()) return null
        return BitmapFactory.decodeFile(f.path)
    }

    fun style(): String = prefs.getString("style", "survive") ?: "survive"

    fun setStyle(style: String) {
        prefs.edit().putString("style", style).apply()
    }

    fun clear() {
        val keep = style()
        prefs.edit().clear().putString("style", keep).apply()
        dir.listFiles()?.forEach { it.delete() }
    }
}
