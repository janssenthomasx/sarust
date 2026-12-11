fn tag(x: i32) -> i32 {
    println!("arg{}", x);
    return x;
}

fn main() {
    println!("{0}:{0}", tag(1));
}
