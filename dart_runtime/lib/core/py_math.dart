// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:typed_data';

import 'calendar_date.dart';

/// Python-parity numeric, rounding, formatting, and calendar utilities.
///
/// Mirrors PeriodIQ's `lib/core/py_math.dart` using exact IEEE-754 binary64
/// decomposition via `ByteData` + `BigInt`.
abstract final class PyMath {
  static const int _generalSigDigits = 6;
  static const int _maxFiniteDoubleDecimalDigits = 310;
  static final BigInt _five = BigInt.from(5);
  static final BigInt _ten = BigInt.from(10);

  /// Python `round(value, digits)`: exact binary HALF_EVEN rounding.
  static double roundTo(double value, int digits) {
    _requireFinite(value);
    if (value == 0.0) {
      return 0.0;
    }

    final exact = _ExactDecimal.fromDouble(value);
    if (digits >= exact.scale) {
      return value;
    }
    if (digits < -_maxFiniteDoubleDecimalDigits) {
      return 0.0;
    }

    final rounded = _roundUnscaled(exact, digits);
    if (rounded.unscaled == BigInt.zero) {
      return 0.0;
    }

    final sign = rounded.negative ? '-' : '';
    final formatted = digits == 0
        ? '$sign${rounded.unscaled}'
        : '$sign${rounded.unscaled}e${-digits}';
    return double.parse(formatted);
  }

  /// Python `f"{value:.{digits}f}"`: exact binary HALF_EVEN fixed-point format.
  static String fixedFormat(double value, int digits) {
    _requireFinite(value);
    if (digits < 0) {
      throw RangeError.value(digits, 'digits', 'Must be non-negative');
    }
    if (value == 0.0) {
      return digits == 0 ? '0' : '0.${'0' * digits}';
    }

    final exact = _ExactDecimal.fromDouble(value);
    final rounded = _roundUnscaled(exact, digits);
    if (rounded.unscaled == BigInt.zero) {
      return digits == 0 ? '0' : '0.${'0' * digits}';
    }

    final sign = rounded.negative ? '-' : '';
    final digitsStr = rounded.unscaled.toString();
    if (digits == 0) {
      return '$sign$digitsStr';
    }
    if (digitsStr.length <= digits) {
      return '${sign}0.${digitsStr.padLeft(digits, '0')}';
    }
    final split = digitsStr.length - digits;
    return '$sign${digitsStr.substring(0, split)}.${digitsStr.substring(split)}';
  }

  /// Python `f"{value:g}"` (`%.6g` by default).
  static String generalFormat(
    double value, {
    int sigDigits = _generalSigDigits,
  }) {
    _requireFinite(value);
    if (sigDigits < 1) {
      throw RangeError.value(sigDigits, 'sigDigits', 'Must be at least 1');
    }
    if (value == 0.0) {
      return '0';
    }

    final exact = _ExactDecimal.fromDouble(value);
    final rawDigits = exact.unscaled.toString();
    var exponent = rawDigits.length - exact.scale - 1;

    String roundedDigits;
    if (rawDigits.length <= sigDigits) {
      roundedDigits = rawDigits;
    } else {
      final drop = rawDigits.length - sigDigits;
      final divisor = _ten.pow(drop);
      var quotient = exact.unscaled ~/ divisor;
      final remainder = exact.unscaled.remainder(divisor);
      final twiceRemainder = remainder << 1;
      if (twiceRemainder > divisor ||
          (twiceRemainder == divisor && quotient.isOdd)) {
        quotient += BigInt.one;
      }
      final qStr = quotient.toString();
      if (qStr.length > sigDigits) {
        exponent += 1;
        roundedDigits = '1';
      } else {
        roundedDigits = qStr;
      }
    }

    var end = roundedDigits.length;
    while (end > 1 && roundedDigits.codeUnitAt(end - 1) == 0x30) {
      end--;
    }
    final trimmed = end == roundedDigits.length
        ? roundedDigits
        : roundedDigits.substring(0, end);

    final sign = exact.negative ? '-' : '';
    if (exponent <= -5 || exponent >= sigDigits) {
      final mantissa = trimmed.length == 1
          ? trimmed
          : '${trimmed[0]}.${trimmed.substring(1)}';
      final expSign = exponent < 0 ? '-' : '+';
      final expAbs = exponent.abs().toString().padLeft(2, '0');
      return '$sign$mantissa' 'e$expSign$expAbs';
    }

    if (exponent < 0) {
      final leadingZeros = '0' * (-exponent - 1);
      return '${sign}0.$leadingZeros$trimmed';
    }

    final intDigits = exponent + 1;
    if (trimmed.length <= intDigits) {
      return '$sign${trimmed.padRight(intDigits, '0')}';
    }
    return '$sign${trimmed.substring(0, intDigits)}.${trimmed.substring(intDigits)}';
  }

  /// Python `round(value)` at scale 0 using HALF_EVEN.
  static int roundHalfEven(double value) {
    _requireFinite(value);
    if (value == 0.0) {
      return 0;
    }
    final exact = _ExactDecimal.fromDouble(value);
    final rounded = _roundUnscaled(exact, 0);
    if (rounded.unscaled == BigInt.zero) {
      return 0;
    }
    final signed = rounded.negative ? -rounded.unscaled : rounded.unscaled;
    if (!signed.isValidInt) {
      throw RangeError.value(
        value,
        'value',
        'Rounded value overflows 64-bit int',
      );
    }
    return signed.toInt();
  }

  /// Python `int(round(value))`.
  static int intRound(double value) => roundHalfEven(value);

  /// Python `statistics.median`. Does not mutate [values].
  static double median(List<double> values) {
    if (values.isEmpty) {
      return double.nan;
    }
    final sorted = List<double>.of(values)..sort();
    final mid = sorted.length ~/ 2;
    if (sorted.length.isOdd) {
      return sorted[mid];
    }
    return (sorted[mid - 1] + sorted[mid]) / 2.0;
  }

  /// Unicode scalar code point count (`text.runes.length`).
  static int unicodeCodePointLength(String text) => text.runes.length;

  /// Signed calendar day difference `a - b` matching Python `(a - b).days`.
  static int daysBetween(CalendarDate b, CalendarDate a) => b.daysUntil(a);

  static CalendarDate? parseIsoDate(String? raw) =>
      CalendarDate.tryParseLenientIso(raw);

  static CalendarDate? parseDateStrictIso(Object? raw) =>
      CalendarDate.tryParseStrictIso(raw);

  static CalendarDate? parseDateFromIsoFormat(Object? raw) =>
      CalendarDate.tryParseIsoFormat(raw);

  static String formatSqliteUtc(DateTime dateTime) {
    final utc = dateTime.toUtc();
    final y = utc.year.toString().padLeft(4, '0');
    final m = utc.month.toString().padLeft(2, '0');
    final d = utc.day.toString().padLeft(2, '0');
    final h = utc.hour.toString().padLeft(2, '0');
    final min = utc.minute.toString().padLeft(2, '0');
    final s = utc.second.toString().padLeft(2, '0');
    return '$y-$m-$d $h:$min:$s';
  }

  static void _requireFinite(double value) {
    if (!value.isFinite) {
      throw ArgumentError.value(value, 'value', 'Must be a finite double');
    }
  }

  static _RoundedDecimal _roundUnscaled(_ExactDecimal exact, int targetScale) {
    final shift = exact.scale - targetScale;
    if (shift <= 0) {
      final scaled = shift == 0
          ? exact.unscaled
          : exact.unscaled * _ten.pow(-shift);
      return _RoundedDecimal(
        negative: scaled != BigInt.zero && exact.negative,
        unscaled: scaled,
      );
    }

    if (shift > 320 && exact.unscaled.bitLength + 2 < shift * 3) {
      return _RoundedDecimal(negative: false, unscaled: BigInt.zero);
    }

    final divisor = _ten.pow(shift);
    var quotient = exact.unscaled ~/ divisor;
    final remainder = exact.unscaled.remainder(divisor);
    final twiceRemainder = remainder << 1;
    if (twiceRemainder > divisor ||
        (twiceRemainder == divisor && quotient.isOdd)) {
      quotient += BigInt.one;
    }

    return _RoundedDecimal(
      negative: quotient != BigInt.zero && exact.negative,
      unscaled: quotient,
    );
  }
}

final class _ExactDecimal {
  final bool negative;
  final BigInt unscaled;
  final int scale;

  const _ExactDecimal({
    required this.negative,
    required this.unscaled,
    required this.scale,
  });

  factory _ExactDecimal.fromDouble(double value) {
    final data = ByteData(8)..setFloat64(0, value, Endian.big);
    final hi = data.getUint32(0, Endian.big);
    final lo = data.getUint32(4, Endian.big);

    final negative = ((hi >> 31) & 1) != 0;
    final expBits = (hi >> 20) & 0x7FF;
    final fracHi = hi & 0xFFFFF;
    final frac = (BigInt.from(fracHi) << 32) | BigInt.from(lo);

    if (expBits == 0 && frac == BigInt.zero) {
      return _ExactDecimal(negative: false, unscaled: BigInt.zero, scale: 0);
    }

    BigInt mantissa;
    int exp2;
    if (expBits == 0) {
      mantissa = frac;
      exp2 = -1074;
    } else {
      mantissa = (BigInt.one << 52) | frac;
      exp2 = expBits - 1075;
    }

    if (exp2 >= 0) {
      return _ExactDecimal(
        negative: negative,
        unscaled: mantissa << exp2,
        scale: 0,
      );
    }

    final trailingZeros = _countTrailingZeros(mantissa);
    final trim = trailingZeros < -exp2 ? trailingZeros : -exp2;
    mantissa >>= trim;
    exp2 += trim;

    if (exp2 == 0) {
      return _ExactDecimal(negative: negative, unscaled: mantissa, scale: 0);
    }

    final scale = -exp2;
    final unscaled = mantissa * PyMath._five.pow(scale);
    return _ExactDecimal(negative: negative, unscaled: unscaled, scale: scale);
  }

  static int _countTrailingZeros(BigInt value) {
    var v = value;
    var count = 0;
    while (v.isEven) {
      v >>= 1;
      count++;
    }
    return count;
  }
}

final class _RoundedDecimal {
  final bool negative;
  final BigInt unscaled;

  const _RoundedDecimal({required this.negative, required this.unscaled});
}
