pub fn extract_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in input.get(start..)?.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return input.get(start..=start + offset);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn extract_json_string_pairs(json: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut rest = json;
    while let Some((key, after_key)) = take_json_string(rest) {
        let Some(after_colon) = after_key.trim_start().strip_prefix(':') else {
            break;
        };
        let Some((value, after_value)) = take_json_string(after_colon) else {
            break;
        };
        pairs.push((key, value));
        rest = after_value;
    }
    pairs
}

pub fn take_json_string(input: &str) -> Option<(String, &str)> {
    let start = input.find('"')? + 1;
    let mut value = String::new();
    let mut chars = input.get(start..)?.char_indices();
    while let Some((offset, ch)) = chars.next() {
        match ch {
            '"' => return input.get(start + offset + 1..).map(|rest| (value, rest)),
            '\\' => {
                let (_, escaped) = chars.next()?;
                value.push(match escaped {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                });
            }
            other => value.push(other),
        }
    }
    None
}

pub fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let (_, after_key) = json.split_once(&format!("\"{key}\""))?;
    let (_, after_colon) = after_key.split_once(':')?;
    let (value, _) = take_json_string(after_colon)?;
    Some(value)
}
