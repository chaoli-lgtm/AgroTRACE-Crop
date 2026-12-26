using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using System.Collections.Generic;

class CropWindow : Form {
    static readonly string Root=AppDomain.CurrentDomain.BaseDirectory;
    static readonly Color Dark=Color.FromArgb(20,50,66), Teal=Color.FromArgb(9,108,105), Grey=Color.FromArgb(83,102,115);
    readonly string[] codes={"demo","templates","lai","regional","potato","wheat","adapt-wheat","custom","diagnostics","sensitivity","map","fit-potato","validate"};
    readonly string[] names={"Run the complete offline demo","Create CSV templates","Retrieve LAI from five bands","Transfer to a new potato region","Predict from potato LAI","Predict winter wheat yield","Adapt wheat LAI locally","Run a custom crop","Diagnose potato errors","Assess wheat LAI sensitivity","Map potato biomass","Calibrate potato parameters","Validate by potato experiment"};
    readonly string[] hints={
        "Run synthetic potato, winter wheat and cereal trials. Export model comparisons, diagnostics and GeoTIFF maps.",
        "Export empty input files, complete synthetic trials and a customizable cereal profile.",
        "Use blue, green, red, red_edge and nir reflectance fractions. Check the spectral coverage report.",
        "Use five-band flights and daily weather. The model estimates LAI and applies the shared potato coefficients.",
        "Supply LAI, NIR and the visit calendar. Use a fitted parameter JSON or leave the optional field empty.",
        "Use seven visits per plot. Fit process parameters on training plots and export held-out predictions.",
        "Provide a separate LAI trial for head adaptation. Assign entire production plots to train or test.",
        "Supply a crop JSON, or use the illustrative maize profile. Calibration uses only rows marked train.",
        "Include observed biomass and tuber mass. Add reference_lai to enable the five matched substitutions.",
        "Compare frozen and adapted LAI, date means, trajectory swaps and proportional changes in a labeled trial.",
        "Choose a schedule of aligned five-band GeoTIFFs and daily weather. Reflectance must be in fractions.",
        "Use labeled source plots only. Export a JSON file for prediction in a separate region.",
        "Withhold each experiment in turn. Keep each plot's complete history in one experiment."};
    ComboBox task=new ComboBox(),model=new ComboBox();
    Label hint,legend,status;
    TextBox[] files=new TextBox[4];
    Button[] buttons=new Button[4];
    Label[] captions=new Label[4];
    Button run,open,fill;
    CheckBox option=new CheckBox();
    TextBox log=new TextBox();
    string last="";
    bool busy=false;
    Label TextAt(string s,int x,int y,int w,int h,float size,Color color,bool strong=false){
        Label l=new Label{Text=s,Location=new Point(x,y),Size=new Size(w,h),Font=new Font("Segoe UI",size,strong?FontStyle.Bold:FontStyle.Regular),ForeColor=color,BackColor=Color.Transparent};
        Controls.Add(l);return l;
    }
    Button ButtonAt(string t,int x,int y,int w,int h,EventHandler action,bool primary=false){
        var b=new Button{Text=t,Location=new Point(x,y),Size=new Size(w,h),FlatStyle=FlatStyle.Flat,ForeColor=primary?Color.White:Dark,BackColor=primary?Teal:Color.White,Cursor=Cursors.Hand};
        b.FlatAppearance.BorderColor=primary?Teal:Color.FromArgb(187,205,212);
        b.Click+=action;Controls.Add(b);return b;
    }
    void Combo(ComboBox b,int x,int y,int w){
        b.DropDownStyle=ComboBoxStyle.DropDownList;b.Location=new Point(x,y);b.Width=w;Controls.Add(b);
    }
    static void ShowFile(string path){
        try{Process.Start(new ProcessStartInfo(path){UseShellExecute=true});}
        catch(Exception ex){MessageBox.Show(ex.Message,"AgroTRACE-Crop");}
    }
    public CropWindow(){
        Text="AgroTRACE-Crop   |   1.0.0"; Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Font=new Font("Segoe UI",10F);AutoScaleMode=AutoScaleMode.Dpi;AutoScaleDimensions=new SizeF(96F,96F);
        ClientSize=new Size(858,662);AutoScroll=true;StartPosition=FormStartPosition.CenterScreen;
        BackColor=Color.FromArgb(245,248,249);MaximizeBox=false;FormBorderStyle=FormBorderStyle.FixedSingle;
        var header=new Panel{Bounds=new Rectangle(0,0,858,83),BackColor=Dark};Controls.Add(header);
        var title=TextAt("AgroTRACE-Crop",26,11,490,38,19,Color.White,true);
        var small=TextAt("Regional transfer and crop adaptation    /    v1.0.0",29,50,550,27,10,Color.FromArgb(177,222,213));
        header.Controls.Add(title);header.Controls.Add(small);
        var guide=ButtonAt("User guide",685,23,145,36,(s,e)=>ShowFile(Path.Combine(Root,"Guide.html")));
        header.Controls.Add(guide);
        TextAt("Workflow",29,101,200,25,10,Dark,true);
        Combo(task,29,126,420);task.Items.AddRange(names);
        legend=TextAt("LAI model",473,101,250,25,10,Dark,true);Combo(model,473,126,355);
        hint=TextAt("",29,165,799,46,10,Grey);
        for(int i=0;i<4;i++){
            int idx=i, y=216+i*43;
            captions[i]=TextAt("",29,y+4,150,26,10,Dark,true);
            files[i]=new TextBox{Bounds=new Rectangle(182,y,541,30),BorderStyle=BorderStyle.FixedSingle};
            Controls.Add(files[i]);buttons[i]=ButtonAt("Browse",733,y-2,95,30,(s,e)=>Browse(idx));
        }
        files[3].Text=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),"AgroTRACE-Crop");
        captions[3].Text="Results folder";
        option.Location=new Point(182,389);option.Size=new Size(570,28);Controls.Add(option);
        run=ButtonAt("Run workflow",29,427,174,40,Start,true);
        fill=ButtonAt("Use synthetic files",216,427,188,40,(s,e)=>Sample());
        open=ButtonAt("Open results",672,427,156,40,(s,e)=>ShowFile(last));open.Enabled=false;
        status=TextAt("Ready",29,486,790,24,10,Teal,true);
        log.Bounds=new Rectangle(29,513,799,121);log.Multiline=true;log.ReadOnly=true;
        log.BackColor=Color.White;log.BorderStyle=BorderStyle.FixedSingle;log.ForeColor=Dark;
        log.Font=new Font("Consolas",9.5F);log.ScrollBars=ScrollBars.Vertical;Controls.Add(log);
        task.SelectedIndexChanged+=(s,e)=>Choose();task.SelectedIndex=0;
        FormClosing+=(s,e)=>{if(busy){e.Cancel=true;MessageBox.Show("Please wait for the current run to finish.");}};
    }
    void Browse(int i){
        if(i==3){
            using(var f=new FolderBrowserDialog()){if(f.ShowDialog()==DialogResult.OK)files[i].Text=f.SelectedPath;}
        }else{
            using(var f=new OpenFileDialog()){
                f.Filter=(i==2&&task.SelectedIndex!=6)?"JSON profile (*.json)|*.json":"CSV table (*.csv)|*.csv";
                if(f.ShowDialog()==DialogResult.OK)files[i].Text=f.FileName;
            }
        }
    }
    void Choose(){
        int n=task.SelectedIndex;
        model.Items.Clear();hint.Text=hints[n];
        bool wheat=n==5, show=n==2||n==3||n==10||wheat;
        model.Visible=legend.Visible=show;
        if(show){
            legend.Text=wheat?"LAI scenario":"LAI checkpoint";
            model.Items.AddRange(wheat?new []{"S2   Adapted heads","S1   Frozen transfer"}:new []{"joint   New site","hebei   Hebei held out","chongqing   Chongqing held out","zhejiang   Sample split"});
            model.SelectedIndex=0;
        }
        option.Visible=(n==3||n==4||n==7||n==8||n==5||n==6||n==9);
        option.Text=n==7?"Fit the profile on training plots before prediction":"Exclude roots from total biomass and adjust HI";
        if(n==5||n==6||n==9)
            option.Text="Legacy comparison only: replace NDRE with NIR (default is NDVI + NDRE)";
        option.Checked=false;
        captions[0].Text=n==10?"Map schedule":n==2?"Spectra":"Visits";
        captions[1].Text="Daily weather";captions[2].Text=n==6?"LAI labels":n==7?"Crop JSON (opt.)":"Fit JSON (opt.)";
        for(int i=0;i<3;i++){
            bool active=(i==0?n>=2:i==1?n>=3:n==6||n==7||n==4||n==3||n==8);
            captions[i].Visible=files[i].Visible=buttons[i].Visible=active;files[i].Clear();
        }
        fill.Enabled=n>=2&&n!=10;
        if(n==10)hint.Text+=" Sample schedules are created by the demo.";
        status.Text="Ready";log.Text=n<2?"No input files needed. A new folder will be created for each run.":"Browse to your own files or open the guide for the input schema.";
    }
    void Sample(){
        int n=task.SelectedIndex;
        var src=Path.Combine(Root,"datasets","synthetic");
        string crop=n==3?"regional":(n==5||n==6||n==9)?"wheat":n==7?"custom":"potato";
        files[0].Text=Path.Combine(src,n==2?"spectra.csv":crop+"_visits.csv");
        if(n>2) files[1].Text=Path.Combine(src,crop+"_weather.csv");
        if(n==6)files[2].Text=Path.Combine(src,"wheat_labels.csv");
        if(n==7)files[2].Text=Path.Combine(Root,"datasets","maize.json");
        if(n==12){
            files[0].Text=Path.Combine(src,"validation_visits.csv");files[1].Text=Path.Combine(src,"validation_weather.csv");
        }
        if(n==3)model.SelectedIndex=1;
        log.Text="Synthetic inputs selected. Results illustrate the workflow only.";
    }
    static string Q(string s){return "\""+s.Replace("\"","")+"\"";}
    async void Start(object sender,EventArgs e){
        int n=task.SelectedIndex;
        try{
            if(String.IsNullOrWhiteSpace(files[3].Text))throw new Exception("Select a results folder.");
            string dest=Path.Combine(Path.GetFullPath(files[3].Text),codes[n]+"-"+DateTime.Now.ToString("yyyyMMdd-HHmmss-fff"));
            var args=new List<string>{"-B","-X","utf8","-m","agrotrace_crop",codes[n],"--out",Q(dest)};
            for(int i=0;i<3;i++)if(files[i].Visible){
                string f=files[i].Text.Trim();
                if(i==2&&n!=6&&f=="")continue;
                if(!File.Exists(f))throw new Exception("Select a valid "+captions[i].Text+" file.");
                args.Add(i==0?"--input":i==1?"--weather":n==6?"--labels":n==7?"--profile":"--parameters");args.Add(Q(f));
            }
            if(model.Visible){args.Add(n==5?"--scenario":"--model");args.Add(model.Text.Split(' ')[0]);}
            if(option.Visible&&option.Checked){
                if(n==5||n==6||n==9){args.Add("--auxiliary");args.Add("nir");}
                else args.Add(n==7?"--fit":"--exclude-roots");
            }
            var psi=new ProcessStartInfo(Path.Combine(Root,"runtime","python.exe"),String.Join(" ",args)){
                WorkingDirectory=Root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,
                StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8};
            psi.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";psi.EnvironmentVariables["OMP_NUM_THREADS"]="1";
            busy=true;run.Enabled=task.Enabled=fill.Enabled=open.Enabled=false;
            status.Text="Running locally...";log.Text="Processing "+names[n].ToLowerInvariant()+Environment.NewLine;
            using(var p=Process.Start(psi)){
                var stdout=p.StandardOutput.ReadToEndAsync();var stderr=p.StandardError.ReadToEndAsync();
                await Task.Run(()=>p.WaitForExit());string text=(await stdout)+"\n"+(await stderr);
                log.Text=text.Trim().Replace("\r","").Replace("\n",Environment.NewLine);
                log.SelectionStart=log.TextLength;log.ScrollToCaret();
                if(p.ExitCode==0){last=dest;open.Enabled=true;status.Text="Completed    /    Open results to view your files";}
                else status.Text="Run stopped    /    Review the message below";
            }
        }catch(Exception ex){status.Text="Run stopped";log.Text=ex.Message;}
        finally{busy=false;run.Enabled=task.Enabled=true;fill.Enabled=n>=2&&n!=10;}
    }
    [STAThread] static int Main(string[] args){
        Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
        using(var w=new CropWindow()){
            if(args.Length==1&&args[0]=="--self-test"){
                for(int i=0;i<w.names.Length;i++){w.task.SelectedIndex=i;if(i>=2&&i!=10){w.Sample();if(!File.Exists(w.files[0].Text))return 2;}}
                return File.Exists(Path.Combine(Root,"runtime","python.exe"))&&File.Exists(Path.Combine(Root,"Guide.html"))?0:3;
            }
            Application.Run(w);
        }
        return 0;
    }
}

