import re

from . import CRITICAL, DEBUG, ERROR, INFO, WARNING, _log, get_log_level

cimport cython
from libc.stdio cimport FILE, fprintf, stderr, stdout
from libc.stdlib cimport free, malloc
from libc.string cimport strchr, strcpy


cdef extern from "stdarg.h":
    ctypedef struct va_list:
        pass
    ctypedef struct fake_type:
        pass
    void va_start(va_list, void* arg) noexcept nogil
    void* va_arg(va_list, fake_type) noexcept nogil
    void va_end(va_list) noexcept nogil
    fake_type int_type "int"
    fake_type double_type "double"

cdef extern from "stdio.h":
    cdef int vfprintf(FILE *stream, const char* format, va_list arg) noexcept nogil


# The conversions that may appear in a format string handed to `Logger`.
#
# `%s` is deliberately absent. The logging methods are declared as C varargs
# (`cpdef void debug(self, str, ...)`) so that they stay callable from `nogil`
# code, and a Python object cannot be passed through a C varargs slot: the
# compiler rejects it outright, and where it does not, it coerces the object to
# a `char *` that this module would then read back as a `PyObject *`. Reading a
# `%s` slot therefore either dereferences a `char *` as an object, or — when the
# message text merely happens to contain "%s" — reads a slot the caller never
# passed and dereferences whatever was on the stack. Both crash.
#
# Formatting a value into the message before logging it costs nothing here (the
# arguments are evaluated at the call site either way) and removes the whole
# class, so string values are formatted by the caller and only the scalar
# conversions travel through varargs. A "%s" left in the message text is now
# inert: no slot is read and the text is logged as-is.
cdef str VARARG_CONVERSIONS = 'xdf'

cdef list get_params(str fmt):
    cdef list params = []
    for idx, p in [(m.start(), m.groups()[0]) for m in re.finditer('%[0-9\.]*([' + VARARG_CONVERSIONS + '])', fmt)]:
        params.append(p)
    return params

cdef list get_args(va_list ap, str fmt):
    cdef list args = []
    for p in get_params(fmt):
        if p in ['d', 'x']:
            args.append(<int> va_arg(ap, int_type))
        elif p == 'f':
            args.append(<double> va_arg(ap, double_type))
        else:
            val = -1
            args.append(0)
    return args

cdef class Logger:
    def __init__(self, str name):
        self.name = name

    cpdef void critical(self, str fmt, ...) noexcept with gil:
        if get_log_level() > CRITICAL:
            return

        cdef va_list ap
        va_start(ap, <void*>fmt)
        cdef list args = get_args(ap, fmt)
        va_end(ap)

        _log(self.name, "CRITICAL", CRITICAL, fmt, args)

    cpdef void error(self, str fmt, ...) noexcept with gil:
        if get_log_level() > ERROR:
            return

        cdef va_list ap
        va_start(ap, <void*>fmt)
        cdef list args = get_args(ap, fmt)
        va_end(ap)

        _log(self.name, "ERROR", ERROR, fmt, args)

    cpdef void warning(self, str fmt, ...) noexcept with gil:
        if get_log_level() > WARNING:
            return

        cdef va_list ap
        va_start(ap, <void*>fmt)
        cdef list args = get_args(ap, fmt)
        va_end(ap)

        _log(self.name, "WARNING", WARNING, fmt, args)

    cpdef void info(self, str fmt, ...) noexcept with gil:
        if get_log_level() > INFO:
            return

        cdef va_list ap
        va_start(ap, <void*>fmt)
        cdef list args = get_args(ap, fmt)
        va_end(ap)

        _log(self.name, "INFO", INFO, fmt, args)

    cpdef void debug(self, str fmt, ...) noexcept with gil:
        if get_log_level() > DEBUG:
            return

        cdef va_list ap
        va_start(ap, <void*>fmt)
        cdef list args = get_args(ap, fmt)
        va_end(ap)

        _log(self.name, "DEBUG", DEBUG, fmt, args)

