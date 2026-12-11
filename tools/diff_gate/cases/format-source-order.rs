fn tag(x: i32) -> i32 {
    println!("arg{}", x);
    return x;
}

fn main() {
    println!("{1}:{0}:{1}", tag(1), tag(2));
}
