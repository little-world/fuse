from std.collections import List

@fieldwise_init
struct Foo(Movable, ImplicitlyCopyable):
    var f: def(Float64) -> Float64

def double(x: Float64) -> Float64:
    return x * 2.0

def main():
    var a = Foo(double)
    print(a.f(3.14159))
