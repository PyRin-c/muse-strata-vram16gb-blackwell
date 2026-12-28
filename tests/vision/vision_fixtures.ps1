# Deterministic local samples for the V5 vision probe. Use Windows PowerShell with Meiryo and Consolas.
param([string]$OutputDir = (Join-Path $PSScriptRoot '..\..\build\vision-fixtures'))
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
foreach ($name in 'table.png', 'digit.png', 'chart.png', 'table-08.txt', 'digit-08.txt', 'roi.png', 'roi_digit.png', 'table-codes.txt', 'digit-codes.txt') {
    if (Test-Path -LiteralPath (Join-Path $OutputDir $name)) { throw "Fixture exists: $name" }
}
Add-Type -AssemblyName System.Drawing
$source = @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Drawing.Text;
public class VisionTestCards {
    public static void Make(string path, int h, int variant) {
        var center = new System.Collections.Generic.List<string>();
        var codes = new System.Collections.Generic.List<string>();
        using(var image=new Bitmap(3840,h,PixelFormat.Format24bppRgb))
        using(var g=Graphics.FromImage(image))
        using(var jp=new Font("Meiryo",20,FontStyle.Bold,GraphicsUnit.Pixel))
        using(var small=new Font("Consolas",18,FontStyle.Regular,GraphicsUnit.Pixel))
        using(var title=new Font("Meiryo",38,FontStyle.Bold,GraphicsUnit.Pixel))
        using(var tiny=new Font("Consolas",14,FontStyle.Regular,GraphicsUnit.Pixel))
        using(var line=new Pen(Color.LightSlateGray,1))
        using(var plot=new Pen(Color.SteelBlue,3)) {
            g.Clear(Color.WhiteSmoke); g.TextRenderingHint=TextRenderingHint.AntiAliasGridFit;
            var ink=Brushes.MidnightBlue;
            g.FillRectangle(ink,0,0,3840,116);
            g.DrawString(h==2160?"視覚テスト   /   製品検査記録     受入・出荷判定":"計測モニタ   /   電圧・温度・稼働時間     日次レポート",title,Brushes.White,40,24);
            var rng=new Random(h);
            for(int r=0;r<3;r++) for(int c=0;c<5;c++) {
                int x=32+c*760, y=146+r*664, id=r*5+c;
                g.FillRectangle(Brushes.White,x,y,730,634);
                g.DrawRectangle(line,x,y,730,634);
                g.FillRectangle(Brushes.AliceBlue,x+1,y+1,728,54);
                g.DrawString("検査区画  "+(id+1).ToString("00")+"      第"+(1+r)+"工場      設備 "+(100+c),jp,ink,x+16,y+10);
                if (h==2160) {
                    g.DrawString("No.    幅 [mm]       重量 [g]       電圧 [V]        製品番号       状態",jp,ink,x+16,y+66);
                    for(int k=0;k<15;k++) {
                        int v=y+110+k*34;
                        if(k%2==0) g.FillRectangle(Brushes.WhiteSmoke,x+1,v-4,728,34);
                        g.DrawString(String.Format(System.Globalization.CultureInfo.InvariantCulture,"{0:00}      {1:F2}         {2:F3}          {3:F2}",k+1,rng.NextDouble()*90,rng.NextDouble()*90,rng.NextDouble()*24),small,ink,x+16,v);
                        string code=id==7 && k==7 ? (variant==0?"QF-2846":"QF-2848") : "MK-"+rng.Next(1000,9999);
                        codes.Add(code);
                        if(id==7) center.Add(code);
                        g.DrawString(code,small,Brushes.Black,x+484,v);
                        g.FillEllipse((k+id)%7==0?Brushes.OrangeRed:Brushes.DarkCyan,x+656,v+4,11,11);
                        g.DrawString((k+id)%7==0?"NG":"OK",tiny,ink,x+682,v);
                    }
                } else {
                    for(int k=0;k<10;k++) {
                        int v=y+96+k*46;
                        g.DrawLine(line,x+80,v,x+708,v);g.DrawString((100-k*10).ToString(),small,ink,x+30,v-10);
                    }
                    int prev=300;
                    for(int i=0;i<120;i++) {
                        int val=300+(int)(Math.Sin(i*0.13+id)*106)+rng.Next(-55,56);
                        g.DrawLine(plot,x+80+i*5,y+prev,x+85+i*5,y+val);prev=val;
                        if(i%10==0) g.DrawString(i.ToString(),tiny,ink,x+80+i*5,y+544);
                    }
                    g.DrawString("警告しきい値  80     センサー ID "+(520+id),jp,ink,x+18,y+582);
                    g.FillRectangle(Brushes.OrangeRed,x+311,y+175,8,8);
                }
            }
            image.Save(path,ImageFormat.Png);
            if (center.Count != 0) {
                System.IO.File.WriteAllLines(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path),
                    System.IO.Path.GetFileNameWithoutExtension(path) + "-codes.txt"), codes.ToArray());
                // Known-panel OCR control only. The main test passes the full 4K input.
                using (var region=image.Clone(new Rectangle(1536,794,768,666),image.PixelFormat))
                    region.Save(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path),
                        variant==0 ? "roi.png" : "roi_digit.png"), ImageFormat.Png);
                System.IO.File.WriteAllLines(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path),
                    System.IO.Path.GetFileNameWithoutExtension(path) + "-08.txt"), center.ToArray());
            }
        }
    }
}
'@
if (-not ('VisionTestCards' -as [type])) {
    Add-Type -TypeDefinition $source -ReferencedAssemblies System.Drawing
}
[VisionTestCards]::Make("$OutputDir\table.png",2160,0)
[VisionTestCards]::Make("$OutputDir\digit.png",2160,1)
[VisionTestCards]::Make("$OutputDir\chart.png",2176,0)
