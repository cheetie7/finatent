import PDFKit
import Foundation
let base=URL(fileURLWithPath:"data/commodity/fundamental_v2/other/check",isDirectory:true)
while let input=readLine(){
 let parts=input.split(separator:" ")
 let url=URL(fileURLWithPath:String(parts[0]))
 guard let doc=PDFDocument(url:url) else {continue}
 for val in parts.dropFirst(){
 let n=Int(val)!
 let dst=base.appendingPathComponent(url.deletingPathExtension().lastPathComponent+"-\(n).txt")
 if FileManager.default.fileExists(atPath:dst.path){continue}
 let pg=doc.page(at:n-1)!
 var rows:[(Double,[(Double,String)])]=[]
 let s=(pg.string ?? "") as NSString
 for k in 0..<min(s.length,pg.numberOfCharacters){
 let ch=s.substring(with:NSRange(location:k,length:1))
 if ch.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {continue}
 guard let b=pg.selection(for:NSRange(location:k,length:1))?.bounds(for:pg) else {continue}
 if let j=rows.firstIndex(where:{abs($0.0-b.midY)<3.0}) {rows[j].1.append((b.minX,ch))}
 else {rows.append((b.midY,[(b.minX,ch)]))}
 }
 var result=""
 for (_,row) in rows.sorted(by:{$0.0>$1.0}) {
 var prev = -50.0
 for (x,c) in row.sorted(by:{$0.0<$1.0}) { if x-prev>13 {result+=" "};result+=c;prev=x }
 result+="\n"
 }
 try result.write(to:dst,atomically:true,encoding:.utf8)
 }
}
